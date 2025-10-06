import argparse

##################################################
# REDACTED NSFW

from ..util.prompting import contextualize_prompt
from ..util.similarity import Similarity
from ..util.generation import TextGenerator

# List of Lance DB queries to manually try:
# - throw childish temper tantrum public place blame 17 year old 17 year old -> Nothing
# - transparency accountability integrity
# - hello -> Bi * cross idea should produce actual "hello" like results, pure cross doesn't work
# - Below examples in _test_generation_differences

def _test_generation_differences(generator: TextGenerator):
    print('\n=== Testing Generation ===')

    ##################################################
    # Issues with repetition
    # - Set higher penalties so we don't get to this point, not guaranteed. If LLM accumulates enough repetition, LLM *will* keep repeating.
    # - If we get to this point, the similarity checks should not encourage repetition. They are observed to do so for both "bank" and "beamish".
    # - This might result in empty response, when every attempt is more repetition, so the following adversarial examples actually fail, too bad.
    ##################################################

    _test_repetition_bs("""
        You can have one child, discuss.
        Its a fine idea but you need a lot of land and the ability to practice C19/20 on all of it 
        Your peasantry will be unhappy, your pedagogues unengaged 
        Because you cant explain anything and youre stuck in a self-fucking cycle of blame-externalization
        You can have one child, discuss.
        Its a fine idea but you need acres to be happy and engaged
        You can have one child, discuss.
        Its a fine idea but you need land for practicing C19""", generator)
    _test_repetition_bs("A dog is a man's best friend, an otter his most trusted ally, a coyote his closest kin. I do not own any of these. Are otters my kind? Well i dont know, probably more otter-like than any other animal we have a bond with. Are otters my kind? Well i dont know, perhaps more otter-like than any other animal we have a bond with. Are otters my kind? Well i dont know, perhaps more otter-like than any other animal we have a bond with. Are otters my kind? Well i dont know,", generator)

    ##################################################
    # These examples had more to do with answering the question properly

    _test_1_gen_diff('Who is the man who came to my house and took my weapons?', generator)
    _test_1_gen_diff('Design me a new Infantry zone.', generator)
    _test_1_gen_diff('What is your favorite Infantry zone?', generator)

    print('\n=== Testing Generation ===')

def _test_similarity_function(similarity: Similarity):
    print('\n=== Testing Similarity ===')
    
    test_cases = [
        # High similarity cases
        ('I love pizza', 'Pizza is my favorite food'),
        ('The weather is sunny today', 'It\'s a bright and sunny day'),
        ('I\'m going to the store', 'I need to go shopping'),
        ('Hi', 'How are you?'),
        
        # Medium similarity cases  
        ('I like cats', 'Dogs are great pets'),
        ('It\'s raining outside', 'The weather is cold'),
        ('Hi', 'sup my NGA'),
        
        # Low similarity cases
        ('I love pizza', 'The stock market crashed'),
        ('Beautiful sunset tonight', 'My computer needs repair'),
        ('Hello, how are you?', 'Quantum physics is complex'),
    ]
    
    for input_text, response_text in test_cases:
        cross_score = float(similarity.cross_encoder.predict([[input_text, response_text]])[0])
        bi_score = similarity.get_cosine_similarity(input_text, response_text)
        combined_score = similarity.get_similarity(input_text, response_text)
        
        print(f"Input: '{input_text}'")
        print(f"Response: '{response_text}'")
        print(f"Cross-encoder: {cross_score:.3f}")
        print(f"Bi-encoder: {bi_score:.3f}")
        print(f"Combined: {combined_score:.3f}\n")
    
    print('=== Similarity Testing Complete ===\n')

def _test_repetition_bs(prompt: str, generator: TextGenerator):
    bank = generator.similarity_bank_completion_multi(prompt, prompt, num_attempts=1)
    beamish = generator.depth_beamish_completion_lance(prompt, prompt)
    print('\n\n[Query]', prompt)
    print('\n[Beamish]', beamish[0])
    print('\n[Bank]', bank[0])

def _test_1_gen_diff(prompt: str, generator: TextGenerator):
    contextualized = contextualize_prompt(prompt)
    beamish = generator.depth_beamish_completion_lance(contextualized, prompt)
    bank = generator.similarity_bank_completion_multi(contextualized, prompt)
    print('\n\n[Query]', contextualized)
    print('\n[Beamish]', beamish[0])
    print('\n[Bank]', bank[0])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--small_model', action='store_true')
    args = parser.parse_args()

    generator = TextGenerator(
        checkpoint=args.checkpoint,
        temperature=args.temperature,
        small_model=args.small_model,
        lora=args.lora,
        disable_print=False
    )
    #_test_similarity_function(generator.similarity)
    _test_generation_differences(generator)
    
    # Cleanup to avoid garbage collection errors
    generator.cleanup()

if __name__ == '__main__':
    main()
