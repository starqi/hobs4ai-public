import argparse
import json
import re
from typing import Any
import umap
import time
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.cluster import HDBSCAN

from ..util.utils import SOME_URL_REGEX
from ..data import TRAINING_ALIAS_TO_DISCORD_USERNAME
from ..util.constants import VECTORIZATION_MODEL

def main():
    # - min_words_per_sentence: Note the purpose is to find clusters of messages with some extra MEANING, not looking for idiosyncratic n-grams
    # * Without dim reduction, min cluster size and samples seem to only work when 3-4... not enough ML experience, but AI confirms sensitivity,
    #   so need dim reduction
    parser = argparse.ArgumentParser()
    parser.add_argument('json_file', type=str)
    parser.add_argument('author', type=str)
    parser.add_argument('json_output', type=str, help='Path to output JSON file containing clusters')
    parser.add_argument('--min_cluster_size', type=int, default=3)
    parser.add_argument('--min_samples', type=int, default=3)
    parser.add_argument('--max_sentences', type=int, default=20000)
    parser.add_argument('--min_words_per_sentence', type=int, default=6)
    parser.add_argument('--append', action='store_true')
    # TODO (Optional) Maybe umap config
    args = parser.parse_args()

    print('Loading similarity model')
    vectorization_model = SentenceTransformer(VECTORIZATION_MODEL)

    with open(args.json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    messages2 = []
    for message in data:
        author = message.get('author')
        if author != args.author:
            continue

        content = message.get('content').strip()
        if 'Joined the server.' == content or 'Pinned a message.' == content or '' == content:
            continue
        # Note: CUSTOM data-set-specific tweaks
        # So we don't cluster around stupid aliases
        content = content.replace('\n', ' ').replace('\r', ' ')
        for alias, username in TRAINING_ALIAS_TO_DISCORD_USERNAME.items():
            content = content.replace(alias, username)
        content = content.replace('@', '')
        # Or URL spam
        content = re.sub(SOME_URL_REGEX, '', content, flags=re.IGNORECASE)

        if len(re.split(r'[.,!?;:\s]+', content)) <= args.min_words_per_sentence:
            continue
        messages2.append(content)

    print(f'{len(messages2)} messages')

    start_time = time.time()
    messages2_subset = messages2[:args.max_sentences]
    embeddings = vectorization_model.encode(messages2_subset)
    end_time = time.time()
    print(f'Encoding took {end_time - start_time:.4f} seconds')

    # These vals produces a satisfying result, but can tune it more
    umap_model = umap.UMAP(n_neighbors=15, n_components=15, min_dist=0.1, metric='cosine')
    umap_embeddings: Any = umap_model.fit_transform(embeddings)
    print('umap shape', umap_embeddings.shape)

    hdbscan = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples, metric='cosine')
    hdbscan.fit(umap_embeddings)

    cluster_to_sentences = {}
    noise_embeddings = []
    noise_sentences = []
    for idx, cluster_id in enumerate(hdbscan.labels_):
        if cluster_id not in cluster_to_sentences:
            cluster_to_sentences[cluster_id] = []
        cluster_to_sentences[cluster_id].append(messages2_subset[idx])

        if cluster_id == -1:
            noise_embeddings.append(embeddings[idx])
            noise_sentences.append(messages2_subset[idx])

    print(f'Found {len(cluster_to_sentences)} clusters')
    print(f'Noise count: {len(noise_embeddings)}')

    not_noise = sorted(
        [sentences for cluster_id, sentences in cluster_to_sentences.items() if cluster_id != -1],
        key=len,
        reverse=True
    )

    with open(args.json_output, 'r+' if args.append else 'w', encoding='utf-8') as f:
        output = json.load(f) + not_noise if args.append else not_noise
        f.seek(0)
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f'Clusters written to {args.json_output}')

    noise_cluster = cluster_to_sentences[-1]
    if noise_cluster and len(noise_cluster) > 1:
        print(f'\n\nNOISE CLUSTER SAMPLES:')
        for sentence in noise_cluster[:50]:
            print(sentence)

    # Create histogram of cluster sizes
    cluster_sizes = [len(sentences) for sentences in not_noise]
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(cluster_sizes)), cluster_sizes, color='steelblue')
    plt.title('Distribution of Cluster Sizes (Excluding Noise)')
    plt.xlabel('Cluster Index (Sorted by Size)')
    plt.ylabel('Number of Messages in Cluster')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()

##################################################
# This doesn't work (obviously)
#
#print('\n\nTrying to cluster noise')
#print('\n\nTrying to cluster noise')
#hdbscan = HDBSCAN(min_cluster_size=3, min_samples=3, metric='cosine')
#hdbscan.fit(noise_embeddings)
#
#cluster_to_noise = {}
#for idx, cluster_id in enumerate(hdbscan.labels_):
#    if cluster_id not in cluster_to_noise:
#        cluster_to_noise[cluster_id] = []
#    cluster_to_noise[cluster_id].append(noise_sentences[idx])
#
#print(f'Found {len(cluster_to_noise)} clusters')
#for cluster_id, sentences in cluster_to_noise.items():
#    print(f'\n\nNOISE CLUSTER: {cluster_id} {len(sentences)} sentences')
#    for sentence in sentences:
#        print(sentence)

##################################################
# Plot the distribution of pairwise cosine distances
#from sklearn.metrics.pairwise import cosine_distances
#import matplotlib.pyplot as plt
#
## embeddings: (n_samples, 768) normalized
#D = cosine_distances(embeddings)
## Take upper triangle (excluding diagonal) to avoid duplicates
#distances = D[np.triu_indices_from(D, k=1)]
#
#plt.hist(distances, bins=50, color='steelblue')
#plt.title('Pairwise Cosine Distance Distribution')
#plt.xlabel('Cosine Distance')
#plt.ylabel('Frequency')
#plt.grid(True)
#plt.show()
