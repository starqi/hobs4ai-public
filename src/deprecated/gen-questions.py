import argparse
import json
import random
import subprocess
import sys

# NOTE: Need to hand delete when model doesn't respond properly, just make sure it isn't often.

def main():
    parser = argparse.ArgumentParser(description='Generate questions from clusters using Ollama for question/answer fine-tuning without derailing style.')
    parser.add_argument('--clusters_json', type=str, required=True)
    parser.add_argument('--output_file', type=str, required=True)
    parser.add_argument('--ollama_model', type=str, default='qq')
    parser.add_argument('--count', type=int, default=None)
    args = parser.parse_args()

    try:
        with open(args.clusters_json, 'r') as f:
            clusters = json.load(f)
    except Exception as e:
        print(f'Error reading clusters JSON: {e}')
        sys.exit(1)

    if not isinstance(clusters, list):
        print('Clusters JSON must be a list of clusters.')
        sys.exit(1)

    print(f'There are {len(clusters)} clusters')

    questions: list[tuple[str, str]] = []
    for idx, cluster in enumerate(clusters):
        if not args.count is None and idx >= args.count:
            break
        if not isinstance(cluster, list) or not cluster:
            print(f'Skipping empty or invalid cluster at index {idx}')
            continue
        answer = random.choice(cluster)
        prompt = f'Instruction: Construct a question, which leads to the following answer: {answer}'
        cmd = ['ollama', 'run', args.ollama_model, prompt]
        try:
            print('Running: ', cmd, idx)
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if result.returncode != 0:
                print(f'ollama failed for cluster {idx}: {result.stderr.strip()}')
                continue
            question = result.stdout.strip()
            question_lower = question.lower()
            if question_lower.startswith('assistant:'):
                print('Skipping output with likely assistant error', question_lower)
                continue

            PREFIX = 'question:'
            PREFIX_LEN = len(PREFIX)
            if question_lower.startswith(PREFIX):
                question = question[PREFIX_LEN:]
            question = question.strip()
            if question:
                questions.append((question, answer))
            else:
                print(f'No output for cluster {idx}?!', question)
        except Exception as e:
            print(f'Error running ollama for cluster {idx}: {e}')

    try:
        with open(args.output_file, 'w') as f:
            for (q, a) in questions:
                f.write(f'Someone asked: {q}?\nI said: {a}\n\n')
        print(f'Wrote {len(questions)} questions to {args.output_file}')
    except Exception as e:
        print(f'Error writing to output file: {e}')
        sys.exit(1)

if __name__ == '__main__':
    main()
