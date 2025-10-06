# Hobs4AI 🦦🧠

A sh*tposting Discord chatbot trained on several years of an idiosyncratic private individual's monologues. Runs locally.

Does not have private Discord data nor the GGUF model. Can probably be adapted to a different dataset, assuming it mostly consists of monologues. There is some abandoned code for training multi-user conversations, but style capture was diluted doing this.

### Architecture

- SmolLM-1.7B fine-tuned on monologues (not conversations, which have poorer style capture). Quantized to GGUF for inference.
  - Luckily, model is big enough and able to hit small training error while retaining general knowledge.
- Uses "I replied:", "They said:" prompting and no special tokens.
- Boosts strength of replies with LanceDB RAG on HDBSCAN clusters of common subjects and rant topics. RAG also allows slight control over how it responds.
- Uses sentence fragment by fragment custom similarity checks to stay on track, either in a beam-search-like way, or with a "similarity bank". A cross encoder * bi-encoder similarity score, plus some anti-looping heuristic, creates a good enough result.
- Integrates with Discord attempting to behave like a real person. Interjects into conversations, mentions people, reads embeds and replies, emulates typing, sends real links/URLs. Goes on monologues reacting to Reddit, and to historical rant topics from clusters.
- Vibe tuned algorithms and hyperparameters until it created satisfying enough outputs. There is no objective benchmark here.
- Has a crappy Twitter web UI as well.
- https://github.com/Tyrrrz/DiscordChatExporter

### Screenshots

⚠️***NSFW*** ⚠️
📸 [Screenshots](screenshots/) 📸

<table>
<tr>
<td><a href="screenshots/Screenshot 2025-09-23 at 12.33.38 AM.png"><img src="screenshots/Screenshot 2025-09-23 at 12.33.38 AM.png" width="300" alt="Screenshot 2025-09-23 at 12.33.38 AM"></a></td>
<td><a href="screenshots/Screenshot 2025-09-24 at 7.01.09 PM.png"><img src="screenshots/Screenshot 2025-09-24 at 7.01.09 PM.png" width="300" alt="Screenshot 2025-09-24 at 7.01.09 PM"></a></td>
</tr>
</table>

### Commands

```bash

# Parse Discord extractor JSON data
python -m src.train.parse_discord_json ./raw-data/Archive/finishing-the-incomplete.json > ./raw-data/Archive/finishing-the-incomplete-parsed.json
python -m src.train.parse_discord_json ./raw-data/Archive/hobs-ayb.json > ./raw-data/Archive/hobs-ayb-parsed.json

# Process single user data for hfukt
python -m src.train.parsed_to_training_one_user raw-data/Archive/completed.json data/hfukt.txt "hfukt" --old_format
python -m src.train.parsed_to_training_one_user raw-data/Archive/completed.json data/hfukt2.txt "hfukt"
python -m src.train.parsed_to_training_one_user raw-data/Archive/completed.json data/hfukt3.txt "hfukt" --new_monologue
# Dump more data on top
python -m src.train.parsed_to_training_one_user --append raw-data/Archive/hobs-ayb-parsed.json data/hfukt.txt "hfukt"
python -m src.train.parsed_to_training_one_user --append raw-data/Archive/hobs-ayb-parsed.json data/hfukt2.txt "hfukt"
python -m src.train.parsed_to_training_one_user --append raw-data/Archive/hobs-ayb-parsed.json data/hfukt3.txt "hfukt" --new_monologue

# Generate clusters for hfukt
python -m src.tools.parsed_to_clusters raw-data/Archive/completed.json hfukt data/hfukt-clusters.json
python -m src.tools.parsed_to_clusters raw-data/Archive/hobs-ayb-parsed.json hfukt data/hfukt-clusters.json --append

# Train the model current standard way
python -m src.train.train --train_file data/hfukt2.txt --double_newline_split
python -m src.train.train --train_file data/hfukt3.txt --double_newline_split
# Shuffle and again, do not load from trainer state, fresh run
python -m src.train.train --train_file data/hfukt2.txt --double_newline_split --random_seed 100 --checkpoint test-trainer/checkpoint-100
python -m src.train.train --train_file data/hfukt3.txt --double_newline_split --random_seed 100 --checkpoint test-trainer/checkpoint-100

# Put clusters and others into LanceDB
python -m src.tools.populate_lancedb
python -m src.tools.view_lancedb --search "spunkadunk"
python -m src.tools.view_lancedb

# Activate virtual environment
source .venv/bin/activate

# Single unit test
python -m unittest tests.test_discord_utils.TestChunkWholeUser.test_actual_chunking

hf auth login
# Use hf upload ...

##################################################
# llama.cpp process for Mac/Linux cloud
# - Need to git clone llama.cpp, Mac: brew doesn't work, some ERNIE model error
# - Mac: pyenv to 3.10 otherwise can't install, but this is only because Mac Python was too new, cloud was OK
# - New venv for llama.cpp, do not re-use normal venv (Mac: make venv with pyenv'd Python) (B/c it deletes lib in the normal venv, so use a new one)
# - In new venv, pip install -r requirements.txt
# - Now finally you can run the Python convert script HF to GGUF
# - curl -LO <their bin URL> to download their binaries, e.g. llama-b6262-bin-ubuntu-x64.zip Github link
# - Use llama-quantize instead "build/bin". Build from source worked on Mac, optional.

python convert_hf_to_gguf.py ~/Desktop/pytorch/test-trainer/hfukt-low2s --outfile ~/Desktop/pytorch/test-trainer/hfukt-low2s.gguf --outtype f16
./build/bin/llama-quantize ~/Desktop/pytorch/test-trainer/hfukt-low2s.gguf ~/Desktop/pytorch/test-trainer/hfukt-low2s-q4km.gguf q4_k_m

##################################################

# Read upload_to_gdrive.py comments
```

### Issues

- Checkpoint reload problems during training...
- Random llama_decode warning? Error? It is still working.

### Issues with prompting

- "rap for me" -> "for me" are stop words and meaning is lost -> Lance separate index column maybe
- CA/EOL inquiries, Lance worked, but prompt eng not working well

### Clean up 

### Next features

- Try non-public Discord configuration?

### Very minor

- Main Lance table should have strict nullability
- All models as GGUF? Use llama.cpp for embedding?
- Rewrite 2019 to current year? Not very frequent issue.
- More emojis? Where?
- Don't care about web. WARNING: This is a development server. Do not use it in a production deployment. Use a production WSGI server instead.
- huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
  - Not using HF.
- Memory usage actual numbers?

### Notes

- pip-tools not supposed to be in requirements.in, install manually
- Repetitions of "@Ellsworth M Toohey star" -> This is literal Discord data...
- Looping/repetition: See sim_test.py and similarity.py
- Discord permissions: Need member intent (to tag people I think) and message/embed intent, and ability to send message and add reactions
- Using the Discord "bot" feature which 
  - 1) Uses WebSockets and doesn't require inbound connections 
  - 2) Doesn't require OAuth but just a token. If you think about it this is a simplified version for small apps like this one.
- Quotes an old news quote, but pretends to be the news anchor
  - Not necessarily wrong, recall Yi Tong example, or citing biomedicine 
  - Training data is like this... (obviously)
- 1 sentence short gen idea is too short, might output 2 words and decide to end
- Used 3 shuffled epochs, constant sample size, monologue data with newlines. Did not like blandness with data having other people in the conversation, didn't bother continuing in that direction
- .ayb -> There is an intentional period in the Discord name I think
- Not including original raw Discord, too big no point, back up separately
- Sticking with similarity against original prompt only
- Simple question answer pairs completely failed, did the opposite and stopped answering questions!
- LanceDB alone doesn't do "me", "like" stop words in "design me a zone like CM and CA", need NLTK
- Cross encoder model needs to be trained on STS (real similarity), not question-answering data
- ChatGPT: 1.7B = a few sentences of RAG
  - Example: Human drama summary -> huge amounts of character tracking, theory of mind, moralizing -> not possible
- Lora never captures style properly
- 135M: low2s hfukt amazing vibe tests, not bothering to tune for now
- 135M 0.6 hfukt too low, no overall understanding or semantics, more gibberish
- No AMD support, select cloud NVIDIA only
- Back when doing tokenized text, dumb problem: tokens inside the actual chat from me pasting samples from this project in there, manually remove them
- Bigger model noticeable more intelligence and high level understanding
  - ChatGPT advised 1B+ Mistral non-instruction tuned or RLHF model, because prompting is only emergent at 1B+ 
  - Comparison: ChatGPT ability to roleplay response to "Backs banned from Infantry" and amazing inference of what the drama really is, with no info.
  - Needed FP16, batch size 1 to even fit into 40 GB GPU.
  - Does not catastrophically forget at all, if vibe benchmark is logic and understanding within typical Hobs topics, and general ability to converse,
    felt no need to even attempt to monitor validation loss.
- When testing, replying to bot -> always marked as a mention of the bot 
- Places tagged with REDACT, forget about hiding aliases, it's in the screenshots too
    - data, raw-data, credential folders
