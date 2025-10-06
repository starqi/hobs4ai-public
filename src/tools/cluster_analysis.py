import json
import matplotlib.pyplot as plt

def main():
    # Read the JSON file
    with open('data/hfukt-clusters.json', 'r') as f:
        clusters = json.load(f)

    # Get cluster sizes
    cluster_sizes = [len(cluster) for cluster in clusters]

    # List the sizes of all clusters
    print('Cluster sizes:')
    for i, size in enumerate(cluster_sizes):
        print(f'Cluster {i + 1}: {size} strings')

    # Summary statistics
    total_clusters = len(clusters)
    total_strings = sum(cluster_sizes)
    avg_cluster_size = total_strings / total_clusters if total_clusters > 0 else 0

    print(f'\nSummary:')
    print(f'Total clusters: {total_clusters}')
    print(f'Total strings: {total_strings}')
    print(f'Average cluster size: {avg_cluster_size:.2f}')

    # Create bar graph
    plt.figure(figsize=(12, 6))
    plt.bar(range(1, len(cluster_sizes) + 1), cluster_sizes)
    plt.xlabel('Cluster Number')
    plt.ylabel('Number of Strings')
    plt.title('Cluster Sizes Distribution')
    plt.grid(True, alpha=0.3)

    # Add some styling
    plt.tight_layout()

    # Show the plot
    plt.show()

    # Optional: Save the plot
    # plt.savefig('cluster_sizes.png', dpi=300, bbox_inches='tight')

if __name__ == '__main__':
    main()
