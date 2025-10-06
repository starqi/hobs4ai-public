import argparse
from ..util.prompting import contextualize_prompt
from ..util.generation import TextGenerator
from ..tools.view_lancedb import connect

def run_prompt_loop(generator: TextGenerator, lancedb_path: str | None):
    print('Interactive mode. Type your prompt and press Enter (Ctrl+C to exit):')
    db = None if lancedb_path is None else connect(lancedb_path)
    if db is None:
        print('Did not use LanceDB')
    else:
        print('Using LanceDB')
    try:
        while True:
            prompt = input('Prompt: ').replace('\\n', '\n').strip()
            if prompt:
                output, score = generator.depth_beamish_completion_lance(
                        contextualize_prompt(prompt),
                        prompt,
                        db)
                #output, score = generator.depth_beamish_completion_lance(
                #        prompt,#contextualize_prompt(prompt),
                #        prompt,
                #        cross_encoder,
                #        vectorization_model)
                #        #db)
                #output, score = generator.similarity_bank_completion_multi_lance(
                #        prompt,  
                #        prompt,
                #        cross_encoder, 
                #        vectorization_model,
                #        None,
                #        1)
                #output = generator.generate_text(prompt, 200, False)
                #score = -1.0
                        
                print(score)
                print(output)
                print()
    except KeyboardInterrupt:
        print('\nExiting interactive mode.')
        exit(0)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--small_model', action='store_true')
    parser.add_argument('--lancedb_path', type=str, default=None, help='Path to LanceDB database, optional')
    args = parser.parse_args()

    generator = TextGenerator(
        checkpoint=args.checkpoint,
        temperature=args.temperature,
        small_model=args.small_model,
        lora=args.lora
    )

    run_prompt_loop(generator, args.lancedb_path)
