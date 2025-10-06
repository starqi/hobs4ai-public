import random
import time
import feedparser
import json
from flask import Flask, send_file, request, Response as FlaskResponse
import threading
from collections import deque
from dataclasses import dataclass
from typing import Literal
import argparse
from ..util.prompting import contextualize_news, contextualize_prompt
from ..tools.view_lancedb import connect
from ..util.generation import TextGenerator

@dataclass
class Response:
    type: Literal['prompt-input', 'prompt', 'cluster', 'news', 'reaction']
    input: str
    response: str
    timestamp: float
    id: int

    def to_dict(self):
        return {
            'type': self.type,
            'input': self.input,
            'response': self.response,
            'timestamp': self.timestamp,
            'id': self.id
        }

def run_web(generator: TextGenerator, lancedb_path: str, clusters: list[list[str]] | None = None):

    RATE_LIMIT_SECONDS = 5
    EARLY_TERM_SIMILARITY_THRESHOLD = 0.4
    RELEVANT_THRESHOLD_OTHERWISE_EMOJI = 0.07
    NEWS_INTEREST_THRESHOLD = 0.2
    CLUSTER_SENTENCE_COUNT = 5
    
    print('Connecting to LanceDB')
    db = connect(lancedb_path)

    # State, DB replacement
    responses: deque[Response] = deque(maxlen=3)
    prompts: deque[tuple[int, str]] = deque()
    response_counter = 0
    lock = threading.Lock()
    wake_event = threading.Event()

    # SSE connection counter and lock
    active_sse_connections = 0
    active_sse_lock = threading.Lock()

    app = Flask(__name__)

    @app.route('/')
    def serve_ui():  # pyright: ignore[reportUnusedFunction]
        return send_file('index.html')

    last_prompt_time_by_ip = {}

    @app.route('/prompt', methods=['POST'])
    def post_prompt():  # pyright: ignore[reportUnusedFunction]
        # No nginx, use remote_addr
        client_ip = request.remote_addr
        now = time.time()
        last_time = last_prompt_time_by_ip.get(client_ip, 0)
        if now - last_time < RATE_LIMIT_SECONDS:
            return 'Too many requests', 429
        last_prompt_time_by_ip[client_ip] = now

        data = request.get_json()
        if 'prompt' not in data:
            return 'Missing prompt field', 400
        prompt = data['prompt']

        nonlocal prompts
        nonlocal responses
        nonlocal response_counter
        nonlocal lock
        with lock:
            prompts.append((response_counter, prompt))
            responses.append(Response(
                type='prompt-input',
                input='',
                response=prompt,
                timestamp=time.time(),
                id=response_counter
            ))
            response_counter += 1

        wake_event.set()
        return 'OK', 200

    @app.route('/stream')
    def stream():  # pyright: ignore[reportUnusedFunction]
        def event_stream():
            nonlocal responses
            nonlocal lock
            nonlocal active_sse_connections
            nonlocal active_sse_lock
            highest_counter_sent = -1
            with active_sse_lock:
                active_sse_connections += 1
                print('active_sse_connections +', active_sse_connections)
            try:
                HEARTBEAT_INTERVAL = 10
                last_yield_time = time.time()
                while True:
                    with lock:
                        to_send = [r for r in responses if r.id > highest_counter_sent]
                    if len(to_send) > 0:
                        print(f'Sending {len(to_send)} incremental responses, highest counter sent so far: {highest_counter_sent}')
                        data = {
                            'responses': [r.to_dict() for r in to_send]
                        }
                        yield f'data: {json.dumps(data)}\n\n'
                        highest_counter_sent = max([r.id for r in to_send])
                        last_yield_time = time.time()
                    elif time.time() - last_yield_time > HEARTBEAT_INTERVAL:
                        yield 'data: \n\n'
                        last_yield_time = time.time()
                    time.sleep(0.5)
            finally:
                with active_sse_lock:
                    active_sse_connections -= 1
                print('active_sse_connections -', active_sse_connections)
        return FlaskResponse(
            event_stream(),
            mimetype='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'Connection': 'keep-alive'
            }
        )

    def start_flask_server(port: int = 8000):
        app.run(host='0.0.0.0', port=port, debug=False, use_reloader=False)

    print('Starting HTTP server in separate thread')
    server_thread = threading.Thread(target=start_flask_server, daemon=True)
    server_thread.start()
    time.sleep(1)
    
    rss_url = 'https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en'
    
    while True:
        try:
            with lock:
                len_prompts = len(prompts)
            if len_prompts >= 1:
                with lock:
                    prompt_tuple = prompts.popleft()
                    prompt_id, prompt = prompt_tuple
                contextualized_prompt = contextualize_prompt(prompt)
                print('[Responding to user prompt]', contextualized_prompt)
                response, similarity = generator.depth_beamish_completion_lance(
                    contextualized_prompt,
                    prompt,
                    db
                )
                response = generator.replace_urls(response)
                print(f'Final Response: (similarity {similarity})', response)
                with lock:
                    if response is None or similarity < RELEVANT_THRESHOLD_OTHERWISE_EMOJI:
                        reactions = ['🤔', '😅', '🫣', '😬', '🫤', '🤨']
                        responses.append(Response(
                            type='reaction',
                            input=str(prompt_id),
                            response=random.choice(reactions),
                            timestamp=time.time(),
                            id=response_counter
                        ))
                    else:
                        responses.append(Response(
                            type='prompt',
                            input=prompt,
                            response=response,
                            timestamp=time.time(),
                            id=response_counter
                        ))

                    response_counter += 1
            else:
                with active_sse_lock:
                    num_connections = active_sse_connections
                if num_connections > 0:
                    if clusters and random.random() < 0.5:
                        cluster = random.choice(clusters)
                        if len(cluster) <= 0:
                            print('Invalid empty cluster, skipping')
                            continue
                        upper = len(cluster) - CLUSTER_SENTENCE_COUNT
                        if upper <= 0:
                            sentences = cluster
                        else:
                            random_index = random.randint(0, upper)
                            sentences = cluster[random_index:random_index + CLUSTER_SENTENCE_COUNT]
                        combined = '. '.join(sentences) + '.'

                        print(f'[Responding to cluster] {combined}')
                        response, similarity = generator.similarity_bank_completion_multi(
                            combined,
                            combined,
                            num_attempts=2,
                            early_term_similarity_threshold=EARLY_TERM_SIMILARITY_THRESHOLD
                        )
                        response = generator.replace_urls(response)

                        if response is None:
                            print('No relevant response!')
                        else:
                            print(f'Final Response: {response} (similarity {similarity})\n\n\n')
                            with lock:
                                responses.append(Response(
                                    type='cluster',
                                    input=combined,
                                    response=response,
                                    timestamp=time.time(),
                                    id=response_counter
                                ))
                                response_counter += 1
                    else:
                        feed = feedparser.parse(rss_url)
                        if not feed.entries or len(feed.entries) == 0:
                            print('No news entries available.')
                        else:
                            random.shuffle(feed.entries)

                            print(f'Checking {len(feed.entries)} RSS entries...')
                            for entry in feed.entries[:3]:
                                if not entry.title:
                                    continue

                                title = str(entry.title)
                                contextualized_title = contextualize_news(title)
                                print(f'[Analyzing] {contextualized_title}')
                                
                                response, similarity = generator.similarity_bank_completion_multi_lance(
                                    contextualized_title,
                                    title,
                                    db,
                                    1,
                                    EARLY_TERM_SIMILARITY_THRESHOLD
                                )
                                response = generator.replace_urls(response)
                                
                                if response is not None and similarity > NEWS_INTEREST_THRESHOLD:
                                    print(f'\n\n\nResponse (similarity {similarity}):')
                                    print(response)
                                    print('\n\n\n')
                                    with lock:
                                        responses.append(Response(
                                            type='news',
                                            input=title,
                                            response=response,
                                            timestamp=time.time(),
                                            id=response_counter
                                        ))
                                        response_counter += 1
                                    break
                                else:
                                    print(f'Not interested (similarity {similarity})')
    
            if len(prompts) <= 0:
                print('\nWaiting before next check...')
                wake_event.clear()
                wake_event.wait(timeout=30)
            else:
                print('\nGoing immediately to next user prompt')
            
        except Exception as e:
            print(f'Error occurred: {e}')
            wake_event.clear()
            wake_event.wait(timeout=30)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--clusters_json', type=str, default=None)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--cluster_sentence_count_agent', type=int, default=5)
    parser.add_argument('--small_model', action='store_true')
    parser.add_argument('--lancedb_path', type=str, default='./lancedb', help='Path to LanceDB database')
    parser.add_argument('--urls_txt', type=str, default=None)
    args = parser.parse_args()

    url_list: list[str] | None = None
    if args.urls_txt:
        with open(args.urls_txt, 'r') as f:
            your_text_data = f.read()
            url_list = your_text_data.split('\n')

    generator = TextGenerator(
        checkpoint=args.checkpoint,
        temperature=args.temperature,
        small_model=args.small_model,
        lora=args.lora,
        url_list=url_list
    )

    clusters: list[list[str]] | None = None
    if args.clusters_json:
        print(f'Loading clusters')
        with open(args.clusters_json, 'r') as f:
            clusters = json.load(f)
            
    run_web(generator, args.lancedb_path, clusters)
