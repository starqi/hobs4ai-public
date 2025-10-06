from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoModelForCausalLM, AutoTokenizer
import re
import math
import torch
import random
from urllib.parse import urlparse
from llama_cpp import CreateCompletionResponse, Llama, StoppingCriteriaList
from typing import Final, cast, Any
from .prompting import contextualize_inject
from ..tools.view_lancedb import MyDBConn, search_lancedb_hybrid
from .similarity import Similarity
from .utils import SOME_URL_REGEX, chunk, brute_force_top_k, pick_random_output_proportionally, get_device_name
from .constants import STANDARD_ANTILOOP_MULT_MIN
from peft import PeftModel
from itertools import groupby

class TextGenerator:

    OTHER_TOKEN: Final[str] = '<|other|>'
    SMALL_MODEL: Final[str] = 'HuggingFaceTB/SmolLM2-135M'
    BIG_MODEL: Final[str] = 'HuggingFaceTB/SmolLM2-1.7B'
        
    model: Final[Any]
    tokenizer: Final[Any]
    other_token_id: Final[int | None]
    newline_token_id: Final[int | None]

    @property
    def cross_encoder(self) -> CrossEncoder:
        return self.similarity.cross_encoder

    @property
    def vectorization_model(self) -> SentenceTransformer:
        return self.similarity.vectorization_model

    def __init__(
        self, 
        checkpoint: str | None,
        temperature: float = 0.7,
        small_model: bool = False,
        lora: bool = False,
        cache_dir: str = './cache',
        url_list: list[str] | None = None,
        # TODO (Minor) Not implemented for Pytorch
        disable_print: bool = False
    ):
        self.base_model: Final[str] = self.SMALL_MODEL if small_model else self.BIG_MODEL
        self.context_tokens: Final[int] = 256 if small_model else 8192 # NOTE HARD CODED
        self.checkpoint: Final[str] = self.base_model if not checkpoint else checkpoint
        self.is_base_model: Final[bool] = self.checkpoint == self.base_model
        print('Is base model?', self.is_base_model)

        self.temperature: Final[float] = temperature
        self.small_model: Final[bool] = small_model
        self.lora: Final[bool] = lora
        self.cache_dir: Final[str] = cache_dir

        self.url_list: Final[list[str]] = url_list or []

        self.url_list_by_netloc: Final[dict[str, list[str]]] = {}
        if self.url_list:
            self._init_url_list_by_netloc()

        print('URL list len', len(self.url_list))
        
        self.device: Final[torch.device] = torch.device(get_device_name())
        print(f'Using device: {self.device}')

        print('Loading similarity models')
        self.similarity: Final[Similarity] = Similarity()

        print(f'Loading tokenizer and model from checkpoint: {self.checkpoint}')
        
        self.is_gguf_mode: bool = self.checkpoint.endswith('.gguf')
        if self.is_gguf_mode:
            print('Using GGUF mode with llama.cpp', self.context_tokens)
            llama_model = self.model = Llama(model_path=self.checkpoint, n_ctx=self.context_tokens, verbose=not disable_print)
            self.tokenizer = None

            other_token_attempt = llama_model.tokenize(self.OTHER_TOKEN.encode('utf-8'), False, True)
            self.other_token_id = None if len(other_token_attempt) != 1 else other_token_attempt[0]
            
            newline_token_attempt = llama_model.tokenize('\n'.encode('utf-8'), False, True)
            self.newline_token_id = None if len(newline_token_attempt) != 1 else newline_token_attempt[0]
        else:
            tokenizer = self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, cache_dir=self.cache_dir)
            print('eos_token_id:', tokenizer.eos_token_id)
            print('Special tokens:', tokenizer.all_special_tokens)

            other_token_attempt = self.tokenizer.encode(self.OTHER_TOKEN)
            self.other_token_id = None if len(other_token_attempt) != 1 else other_token_attempt[0]
            
            newline_token_attempt = self.tokenizer.encode('\n')
            self.newline_token_id = None if len(newline_token_attempt) != 1 else newline_token_attempt[0]

            if not self.is_base_model: # FYI
                print('NOT going to seriously maintain the HuggingFace text generation params, always use GGUF mode for the real bot')

            model: Any
            if self.is_base_model or not self.lora:
                model = AutoModelForCausalLM.from_pretrained(self.checkpoint, cache_dir=self.cache_dir)
            else:
                model = AutoModelForCausalLM.from_pretrained(self.base_model, cache_dir=self.cache_dir)
                model.resize_token_embeddings(len(tokenizer))
                model = PeftModel.from_pretrained(model, self.checkpoint)
            model = model.to(self.device)
            model.eval()
            self.model = model

            print(model)
            print('Memory footprint:', model.get_memory_footprint()/1e6, 'MB')

        print(f'{self.OTHER_TOKEN} ID:', self.other_token_id)
        print('Newline token ID:', self.newline_token_id)

        if disable_print:
            print('Disabling print')
            self._print2 = lambda s, *a: None

    def init_for_tests(self, test_urls: list[str]):
        self.url_list = test_urls # pyright: ignore[reportAttributeAccessIssue]
        self.url_list_by_netloc = {} # pyright: ignore[reportAttributeAccessIssue]
        self._init_url_list_by_netloc()

    def _init_url_list_by_netloc(self):
        for k, v in groupby(self.url_list, lambda x: urlparse(x).netloc.lower()):
            self.url_list_by_netloc[k] = list(v)

    def _print2(self, s: str, *a: Any):
        print(s, *a)

    def cleanup(self):
        """AI generated for random error at the end of "make sim-test". Explicitly cleanup resources to avoid garbage collection errors"""
        if self.is_gguf_mode and hasattr(self.model, 'close'):
            try:
                self.model.close()
            except Exception:
                pass # Ignore cleanup errors

    def generate_text(self, prompt: str, output_len: int = 256, stop_on_newline: bool = False) -> str:
        """
        The core method which actually hits the LLM.
        Returns `output_len` sized response to `prompt`. GGUF is the "production" mode to use.
        """
        if self.is_gguf_mode:
            llama_model = cast(Llama, self.model)
            context_size = llama_model.n_ctx()
            # TODO (Optional) Will allow injection of special tokens for now across all sources, BUT not doing special tokens anymore
            prompt_tokens = llama_model.tokenize(prompt.encode('utf-8'), False, True)
            prompt_token_count = len(prompt_tokens)
            context_percentage = (prompt_token_count / context_size) * 100
            self._print2(f"Context usage: {prompt_token_count}/{context_size} tokens ({context_percentage:.1f}%)")
            def other_token_stopping_criteria(input_ids: Any, _):
                return input_ids[-1] == self.other_token_id
            
            def newline_token_stopping_criteria(input_ids: Any, _):
                return input_ids[-1] == self.newline_token_id
            
            stopping_criteria_list = []
            if self.other_token_id is not None:
                stopping_criteria_list.append(other_token_stopping_criteria)
            if stop_on_newline and self.newline_token_id is not None:
                stopping_criteria_list.append(newline_token_stopping_criteria)
            
            # Gemini suggestions: top/min p is fine, no opinion.
            # Temperature: 0.7 to 1.1.
            # top k: 40 to 80, a filter after top p.
            # Aggressive LLM suggestions repeat = 1.4 (multiplicative, divide by 1.4^count), freq = 1.0 (additive),
            # benchmark against broken repetition examples.
            result = llama_model.create_completion(
                prompt_tokens,
                max_tokens=output_len,
                temperature=self.temperature,
                top_k=70,
                repeat_penalty=1.4,
                frequency_penalty=1.0,
                stopping_criteria=StoppingCriteriaList(stopping_criteria_list) if stopping_criteria_list else None,
                stream=False,
                echo=False
                )
            # TODO (Minor) Have not tested special tokens with GGUF ever
            return cast(CreateCompletionResponse, result)["choices"][0]["text"]
        else:
            if self.tokenizer is None:
                raise Exception('Unexpected no tokenizer when using Pytorch generation')
            inputs = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
            max_tokens = self.model.config.max_position_embeddings
            prompt_token_count = inputs.shape[1]
            context_percentage = (prompt_token_count / max_tokens) * 100
            self._print2(f"Context usage: {prompt_token_count}/{max_tokens} tokens ({context_percentage:.1f}%)")

            ################################################## 
            # NOT going to seriously maintain the HuggingFace text generation params,
            # always use GGUF mode for the real bot.
            ################################################## 

            with torch.no_grad():
                self._print2('HF actual model class', type(self.model))

                eos_tokens = []
                if self.other_token_id is not None:
                    eos_tokens.append(self.other_token_id)
                if stop_on_newline and self.newline_token_id is not None:
                    eos_tokens.append(self.newline_token_id)
                
                # TODO (Optional) The typing here is a mess? Just google the params for "generate"
                # TODO Test max_length, never tested or implemented frequency penalty above for GGUF
                outputs = self.model.generate(
                    inputs,
                    max_length=output_len + prompt_token_count,
                    num_return_sequences=1,
                    do_sample=True,
                    repetition_penalty=1.4,
                    temperature=self.temperature,
                    top_k=70,
                    # TODO Not tested for Pytorch
                    eos_token_id=eos_tokens if eos_tokens else None
                    )
                decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                prompt_no_tokens = re.sub('<\\|[a-zA-Z0-9]+\\|>', '', prompt) if self.other_token_id is not None else prompt
                #self.print2('DEBUG', prompt_no_tokens, 'DEBUG')
                return decoded[len(prompt_no_tokens):]

    def similarity_bank_completion(
        self,
        contextualized_input: str,
        input: str,
        token_length: int = 125,
        similarity_threshold: float = 0.2,
        similarity_bank: float = 0.2,
        similarity_bank_max: float = 0.5,
        reattempt_similarity_bank: float = 0.2,
        fix_attempts: int = 3,
        antiloop_mult_min: float = STANDARD_ANTILOOP_MULT_MIN # e.g. If 60% of words are in the previous segments, fail segment
    ) -> tuple[str, float]:
        """
        Tries to produce a response which internal consistency using similarity,
        outputting roughly `token_length`.

        Returns:
            Tuple: Response, the remaining "similarity bank".
            Possible for empty response (completely irrelevant).
        """

        # Less-tweakable constants
        CHUNK_WORD_COUNT = 25

        contextualized_input_curr = contextualized_input
        response = ''
        sentence_count = 0

        for i in range(fix_attempts):
            _response = self.generate_text(contextualized_input_curr, math.floor(token_length / (i + 1))) # Some dumb way to make 2nd attempt not reset full length
            _response_chunks: list[str] = [' '.join(c) for c in chunk(_response.split(' '), CHUNK_WORD_COUNT)]

            _broke = False
            # One by one, evaluate chunk for relevance to previous chunks
            for sentence in _response_chunks:
                similarity, antiloop_mult = self.similarity.get_similarity_antiloop(contextualized_input_curr, input, sentence)
                self._print2('\n\nDEBUG anti-loop multiplier, m:', antiloop_mult, 's:', similarity)
                if antiloop_mult < antiloop_mult_min:
                    self._print2(f'\n[Chunk FAIL Antiloop. {antiloop_mult}]\n', contextualized_input_curr, '-----', sentence)
                    _broke = True
                    break
                delta = similarity - similarity_threshold
                similarity_bank += delta
                similarity_bank = min(similarity_bank_max, similarity_bank)
                if similarity_bank > 0:
                    self._print2(f'\n[Chunk still OK. Delta={delta} Similarity={similarity}, Remaining bank={similarity_bank}]\n',
                        contextualized_input_curr, '-----', sentence)
                    contextualized_input_curr += sentence
                    response += sentence
                    sentence_count += 1
                else:
                    self._print2(f'\n[Chunk FAIL. Delta={delta} Similarity={similarity}, Remaining bank={similarity_bank}]\n',
                        contextualized_input_curr, '-----', sentence)
                    _broke = True
                    break

            if not _broke:
                break # Got a complete token_length response with good enough similarity -> stop
            else:
                # Some sentence was irrelevant, incomplete -> re-attempt
                similarity_bank = reattempt_similarity_bank

        response = response.strip()
        if len(response) >= 1: # If empty irrelevant response, don't bother
            response += self.generate_text(response, stop_on_newline=True)

        return response, similarity_bank

    # TODO (Minor) Token length configurability if necessary
    def similarity_bank_completion_multi(
        self,
        contextualized_prompt: str,
        prompt: str,
        num_attempts: int = 3,
        early_term_similarity_threshold: float | None = None
    ) -> tuple[str | None, float]:
        """
        Calls `similarity_bank_completion` but with multiple attempts.

        Args:
            similarity_threshold: Early termination similarity threshold if similar enough response.

        Returns:
            Tuple: Response, best similarity score
        """
        if num_attempts < 1:
            raise ValueError("num_attempts must be at least 1")
            
        best_response = None
        best_similarity = float('-inf')
        
        for i in range(num_attempts):
            self._print2(f'Generating response {i+1} of {num_attempts}...')
            response, _ = self.similarity_bank_completion(contextualized_prompt, prompt)
            self._print2('Response:', response)
            if response == '': # Possible for empty response (completely irrelevant).
                self._print2('Empty irrelevant response!')
                continue
            similarity = self._get_similarity_urls(prompt, response)
            self._print2(f'Similarity: {similarity}')
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_response = response
            if early_term_similarity_threshold and similarity > early_term_similarity_threshold:
                break
        
        return best_response, best_similarity

    def similarity_bank_completion_multi_lance(
        self,
        contextualized_prompt: str,
        prompt: str,
        db: MyDBConn | None,
        num_attempts: int = 3,
        early_term_similarity_threshold: float | None = None
    ) -> tuple[str | None, float]:
        """Calls `similarity_bank_completion_multi` with RAG from Lance."""
        if db is not None:
            lance_results = search_lancedb_hybrid(self.vectorization_model, db.main_table, prompt, search_limit=10)
            if lance_results is not None and len(lance_results) > 0:
                result = pick_random_output_proportionally(lance_results)
                if result is not None:
                    contextualized_prompt = contextualize_inject(result[1], contextualized_prompt)
                    self._print2('[Post-inject]', result[0], contextualized_prompt)
        return self.similarity_bank_completion_multi(contextualized_prompt, prompt, num_attempts, early_term_similarity_threshold)

    # TODO (Minor) Token length, Lance search limit configurability if necessary. Current values = very short response, but not too short
    def depth_beamish_completion_lance(
        self,
        contextualized_prompt: str,
        prompt: str,
        db: MyDBConn | None = None
    ) -> tuple[str | None, float]:
        """Runs `depth_beamish_completion` with RAG."""
        if db is not None:
            lance_results = search_lancedb_hybrid(self.vectorization_model, db.main_table, prompt, search_limit=10)
            if lance_results is not None and len(lance_results) > 0:
                result = pick_random_output_proportionally(lance_results)
                if result is not None:
                    contextualized_prompt = contextualize_inject(result[1], contextualized_prompt)
                    self._print2('[Post-inject]', result[0], contextualized_prompt)
        return self.depth_beamish_completion(contextualized_prompt, prompt, 4, 2, 30, 60)

    def depth_beamish_completion(
        self,
        contextualized_prompt: str,
        prompt: str,
        attempts: int,
        top_k: int,
        output_tokens_per_segment: int,
        total_output_tokens: int,
    ) -> tuple[str | None, float]:
        """See `_depth_beamish_completion`"""
        output, _ = self._depth_beamish_completion(
            prompt,
            attempts,
            top_k,
            output_tokens_per_segment,
            total_output_tokens,
            0,
            contextualized_prompt,
            '',
            0.0
        )
        output = output.strip()
        if len(output) >= 1:
            # Ensure incomplete trailing sentence ends
            output += self.generate_text(output, stop_on_newline=True)
            proper_similarity = self._get_similarity_urls(prompt, output)
            return output, proper_similarity
        else:
            return None, 0.0

    def _depth_beamish_completion(
        self,
        # Fixed params
        prompt: str,
        attempts: int,
        top_k: int,
        output_tokens_per_segment: int,

        # Recursive accumulators
        output_tokens_remaining: int,
        depth: int,
        contextualized_prompt_accumulator: str,
        response_accumulator: str,
        score_accumulator: float,
        
        antiloop_mult_min: float = STANDARD_ANTILOOP_MULT_MIN) -> tuple[str, float]:

        """
        Scenario is for quick chat messages, therefore rough assumption is every "segment" should stay on track.
        Explores a variety of completions, using current segment to gauge whether to give up and prune. 
        Compares similarity against `prompt`.
        Cannot return None but can return blank when `response_accumulator` begins as blank.
        """

        indentation = '---' * depth
        self._print2(f'{indentation} RESPONSE_GATHERED: {response_accumulator}, REMAINING: {output_tokens_remaining}')
        if output_tokens_remaining <= 0:
            self._print2('END')
            # Technically both versions are accurate, but since we always init score acc as 0.0, it adds an extra +1
            return response_accumulator, score_accumulator / max(depth, 1)
            #return (response_accumulator, score_accumulator / (depth + 1)) 

        outputs = [self.generate_text(contextualized_prompt_accumulator, output_tokens_per_segment) for _ in range(attempts)]
        _outputs_with_score = [(o, self.similarity.get_similarity_antiloop(contextualized_prompt_accumulator, prompt, o))
                for o in outputs]
        for x in _outputs_with_score:
            self._print2('\n\nDEBUG anti-loop multiplier, m:', x[1][1], 's:', x[0])
        outputs_with_score = [(x[0], x[1][0]) for x in _outputs_with_score if x[1][1] >= antiloop_mult_min]
        self._print2(f'{indentation} ATTEMPTS_SCORES {[score for _, score in outputs_with_score]}')
        if len(outputs_with_score) <= 0: # If all segment attempts failed due to horrible looping
            return response_accumulator, score_accumulator / max(depth, 1)

        self._print2(f'{indentation} ATTEMPTS {[x[:200] for x, _ in outputs_with_score]}')
        top_k_results = brute_force_top_k(outputs_with_score, top_k)
        self._print2(f'{indentation} TOP_K_SCORES {[score for _, score in top_k_results]}')
        recursed = [self._depth_beamish_completion(
            prompt,
            attempts,
            top_k,
            output_tokens_per_segment,

            output_tokens_remaining - output_tokens_per_segment,
            depth + 1,
            contextualized_prompt_accumulator + top_k_str,
            response_accumulator + top_k_str,
            score_accumulator + top_k_score
        ) for top_k_str, top_k_score in top_k_results]
        self._print2(f'{indentation} RECURSE_DONE')
        return brute_force_top_k(recursed, 1)[0]

    def short_sentence_multi_lance(
        self,
        contextualized_prompt: str,
        prompt: str,
        db: MyDBConn | None,
        num_attempts: int = 3,
        early_term_similarity_threshold: float | None = None
    ) -> tuple[str | None, float]:
        """
        Think of it as `similarity_bank_completion_multi_lance` 
        but generating a short message instead of a long one, by 
        ending at the first newline. This is failing a bit with extremely short messages.
        """

        if db is not None:
            lance_results = search_lancedb_hybrid(self.vectorization_model, db.main_table, prompt, search_limit=10)
            if lance_results is not None and len(lance_results) > 0:
                result = pick_random_output_proportionally(lance_results)
                if result is not None:
                    contextualized_prompt = contextualize_inject(result[1], contextualized_prompt)
                    self._print2('[Post-inject]', result[0], contextualized_prompt)

        best_response = None
        best_similarity = float('-inf')
        for i in range(num_attempts):
            response = self.generate_text(contextualized_prompt, 256, True).strip()
            if len(response) > 0:
                similarity = self._get_similarity_urls(prompt, response)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_response = response
                if early_term_similarity_threshold and similarity > early_term_similarity_threshold:
                    break
        return best_response, best_similarity

    def replace_urls(self, text: str | None) -> str | None:
        """
        Replace URLs in text with URLs from `self.url_list`, preferring same netloc matches (true domain name too hard).
        None -> None typing makes it more convenient at times.
        """
        if text is None:
            return None
        if not self.url_list_by_netloc:
            return text
            
        def replace_url(match: re.Match[str]) -> str:
            whole_match = match.group(0)
            # Remove trailing punctuation that might not be part of URL, e.g. www.com., or www.com,
            trailing_punct = re.findall(r'[.,;:!?)\]}]+$', whole_match)

            in_text_netloc = urlparse(whole_match).netloc.lower()
            same_netlocs = self.url_list_by_netloc.get(in_text_netloc)
            result = random.choice(same_netlocs if same_netlocs else self.url_list)
            if len(trailing_punct) >= 1:
                result += trailing_punct[0]
            self._print2('[Replace URL]', whole_match, in_text_netloc, len(same_netlocs or []), trailing_punct, result)

            return result
        
        return re.sub(SOME_URL_REGEX, replace_url, text, flags=re.IGNORECASE)

    def _get_similarity_urls(self, prompt: str, response: str) -> float:
        """Forces stronger similarity between pure URL output and a request for URLs."""
        has_url = re.search(SOME_URL_REGEX, response, re.IGNORECASE) is not None
        if has_url:
            response += '\nI got some links and URLs here.'
            print('[Adding link/URL prompt for similarity]', response[-100:])
        return self.similarity.get_similarity(prompt, response)
