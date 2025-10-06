.PHONY: web discord loop sim-test setup-training test

# Repetitive predictable commands only
# REDACTED Guild names

web:
	python -m src.run.web --checkpoint ./test-trainer/hfukt-ayb-q4km.gguf --clusters_json ./data/hfukt-clusters.json --urls_txt data/hfukt2-urls.txt

discord:
	python -m src.run.discord_bot --urls_txt data/hfukt2-urls.txt --checkpoint ./test-trainer/hfukt-ayb-q4km.gguf --clusters_json ./data/hfukt-clusters.json --discord_token $(shell cat .discord_token) --guilds_filter "GuildA, GuildB"

loop:
	python -m src.run.prompt_loop --checkpoint ./test-trainer/hfukt-ayb-q4km.gguf --temperature 0.9

loopl:
	python -m src.run.prompt_loop --checkpoint ./test-trainer/hfukt-ayb-q4km.gguf --temperature 0.9 --lancedb_path ./lancedb

sim-test:
	python -m src.run.sim_test --checkpoint ./test-trainer/hfukt-ayb-q4km.gguf --temperature 0.9

setup-training:
	TRAINING_ONLY=1 ./setup.sh

test:
	python -m unittest discover tests/ -v

countloc:
	cloc --include-lang=Python,HTML,Javascript src/ tests/
