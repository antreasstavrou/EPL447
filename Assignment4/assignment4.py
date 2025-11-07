import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
import time


def kmeans(data, K, thresh, n_iter, n_attempts):
    """
    Cluster data in K clusters using the K-Means algorithm
    :param data: numpy.array(float), the input data array with N (#data) x D (#feature_dimensions) dimensions
    :param K: int, number of clusters
    :param thresh: float, convergence threshold
    :param n_iter: int, #iterations of the K-Means algorithm
    :param n_attempts: int, #attempts to run the K-Means algorithm
    :return:
    compactness: float, the sum of squared distance from each point to their corresponding centers
    labels: numpy.array(int), the label array with Nx1 dimensions, where it denotes the corresponding cluster of
    each data point
    centers : numpy.array(float), a KxD array with the final centroids
    """
    assert len(data.shape) == 2, "data should be a 2D array"
    assert K>0, "K should be a positive integer"
    assert n_iter > 0, "n_iter should be a positive integer"
    assert n_attempts > 0, "n_attempts should be a positive integer"
    assert thresh > 0, "thresh should be a positive float"
    assert len(data) > K, "data should have more points than clusters"
    np.random.seed(10666)
    # Choose k random centroids from data
    random_indices = np.random.choice(data.shape[0], K, replace=False)
    centroids = []
    centroids.append(data[random_indices])
    compactness = 0
    for i in range(n_attempts):
        # Assign each point to the cluster with the nearest centroid based on the Squared Euclidean distance
        labels = np.zeros(data.shape[0], dtype=int)
        distances = np.zeros((data.shape[0], K))
        for j in range(K):
            distances[:, j] = np.sum((data - centroids[i][j]) ** 2,axis=1)
        # Assign each point to the nearest centroid
        labels = np.argmin(distances, axis=1)
        # Update the centroids by taking the mean of the points assigned to each cluster
        new_centroids = np.zeros((K, data.shape[1]))
        for j in range(K):
            new_centroids[j] = np.mean(data[labels == j], axis=0)
        # print(new_centroids)
        centroids.append(new_centroids)
        # Calculate compactnes using WCSS (Within-Cluster Sum of Squares)
        for j in range(K):
            compactness += np.sum((data[labels == j] - centroids[i][j]) ** 2)
        # Check for convergence
        if np.sqrt(np.sum((centroids[i]-centroids[i-1])**2)) < thresh:
            break
    return compactness, labels, centroids[-1]
        
def create_ijrgb_vector(input_image):
    rgb_vector = np.reshape(input_image,(input_image.shape[0]*input_image.shape[1], 3)).astype(np.float32)
    # Create (i,j,r,g,b) feature vector
    ijrgb_vector = np.zeros((input_image.shape[0]*input_image.shape[1], 5),dtype=np.float32)# Create coordinate grids
    i_coords, j_coords = np.meshgrid(np.arange(input_image.shape[0]), np.arange(input_image.shape[1]), indexing='ij')

    # Flatten the coordinate grids
    i_flat = i_coords.flatten()
    j_flat = j_coords.flatten()
    
    # Fill in i and j coordinates
    ijrgb_vector[:, 0] = i_flat
    ijrgb_vector[:, 1] = j_flat
    ijrgb_vector[:, 2:] = rgb_vector[:, :]
    return ijrgb_vector

def nn_graph(input_image, k=10):
    """
    Create a graph based on the k-nearest neighbors of each pixel in the (i,j,r,g,b) feature space.
    Edge weights are calculated as the Euclidean distance of the node's features
    and its corresponding neighbors.
    :param input_image: numpy.array(uint8), input image of HxWx3 dimensions
    :param k: int, nearest neighbors for each node
    :return:
    graph: tuple(V: numpy.array(int), E: <graph connectivity representation>), the NN-graph where
    V is the set of pixel-nodes of (W*H)x2 dimensions and E is a representation of the graph's
    undirected edges along with their corresponding weight
    """
    assert len(input_image.shape) == 3, "input_image should be a 3D array"
    assert k > 0, "k should be a positive integer"
    
    ijrgb_vector = create_ijrgb_vector(input_image)
    
    nbrs = NearestNeighbors(metric="euclidean").fit(ijrgb_vector)
    adj_matrix = nbrs.kneighbors_graph(ijrgb_vector, n_neighbors=k + 1, mode='distance')
    rows, cols = adj_matrix.nonzero()
    indices = np.where(rows <=cols)
    adj_matrix[rows[indices], cols[indices]] = 0
    rows, cols = adj_matrix.nonzero()
    weights = np.array(adj_matrix[rows, cols]).flatten()
    # breakpoint()
    # Create nodes
    nodes = np.zeros((input_image.shape[0]*input_image.shape[1]*2),dtype=np.float32)
    # Create edges
    edges = np.zeros((len(rows), 3),dtype=np.float32)
    # Fill in edges
    edges[:, 0] = rows
    edges[:, 1] = cols
    edges[:, 2] = weights
    # Fill in nodes
    nodes[0:input_image.shape[0]*input_image.shape[1]] = ijrgb_vector[:, 0]
    nodes[input_image.shape[0]*input_image.shape[1]:] = ijrgb_vector[:, 1]
    # breakpoint()
    return (nodes, edges)
    

def segmentation(G, k, min_size):
    """
    Segment the image base on the Efficient Graph-Based Image Segmentation algorithm.
    :param G: tuple(V, E), the input graph
    :param k: int, sets the threshold k/|C|
    :param min_size: int, minimum size of clusters
    :return:
    clusters: numpy.array(int), a |V|x1 array where it denotes the cluster for each node v of the graph
    """
    assert k > 0, "k should be a positive integer"
    assert min_size > 0, "min_size should be a positive integer"
    
    V, E = G
    # Sort edges based on weights
    sorted_indices = np.argsort(E[:, 2])
    sorted_edges = E[sorted_indices]
    # Initial Segmentation
    previous_clusters = np.arange(int(V.shape[0]/2), dtype=int)
    new_clusters = previous_clusters.copy()
    subgraph_weights = np.zeros(int(V.shape[0]/2), dtype=float)
    for edge in tqdm(sorted_edges,desc="Segmenting",colour="green"):
        # Get the current edge
        vi,vj,weight = edge[0], edge[1], edge[2]
        # Get the nodes of the edge
        ci = previous_clusters[int(vi)]
        cj = previous_clusters[int(vj)]
        # breakpoint()
        if ci!=cj:
            # breakpoint()
            Ci = np.where(previous_clusters == ci)[0]
            Cj = np.where(previous_clusters == cj)[0]
            if weight <= min( subgraph_weights[ci] +k/float(len(Ci)), subgraph_weights[cj] +k/float(len(Cj))):
                vp = ci
                if len(Ci) < len(Cj):
                    vp = cj
                new_clusters[Ci] = vp
                new_clusters[Cj] = vp
                # Update the subgraph weights
                subgraph_weights[vp] = weight
                previous_clusters = new_clusters.copy()
            else:
                new_clusters = previous_clusters.copy()
        else:
            new_clusters = previous_clusters.copy()
    print()
    # Post processing merge small clasters with bigger ones if connected by an edge
    # Get the unique clusters
    unique_clusters = np.unique(new_clusters)
    # Create a dictionary to hold the cluster sizes
    cluster_sizes = {cluster: np.sum(new_clusters == cluster) for cluster in unique_clusters}
    for edge in tqdm(sorted_edges,desc="Post processing", colour="green"):
        vi, vj, weight = edge[0], edge[1], edge[2]
        ci = new_clusters[int(vi)]
        cj = new_clusters[int(vj)]
        if ci != cj:
            # Check if the clusters are small enough to merge
            if cluster_sizes[ci] < min_size and cluster_sizes[cj] >= min_size:
                # Merge the clusters
                new_clusters[new_clusters == ci] = cj
                # Update the cluster sizes
                cluster_sizes[cj] += cluster_sizes[ci]
                cluster_sizes.pop(ci, None)
            elif cluster_sizes[cj] < min_size and cluster_sizes[ci] >= min_size:
                # Merge the clusters
                new_clusters[new_clusters == cj] = ci
                # Update the cluster sizes
                cluster_sizes[ci] += cluster_sizes[cj]
                cluster_sizes.pop(cj, None)
    print()
    return new_clusters    
        
def main():
    # Load the image
    img = cv2.imread("data/home.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.title("Original Image")
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    
    K, thresh, n_iter, n_attempts = 4, 1.0, 10, 10
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, n_iter, thresh)
    rgb_vector = np.reshape(img,(img.shape[0]*img.shape[1], 3)).astype(np.float32)
    
    compactness, label, center = cv2.kmeans(rgb_vector, K, None, criteria, n_attempts, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    result = center[label.flatten()]
    result=result.reshape((img.shape))
    cv2_clustered_image = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    plt.subplot(1, 2, 1)
    plt.title("OpenCV K-Means Clustering")
    plt.imshow(cv2_clustered_image)
    plt.axis('off')    
    
    compactness,label,center = kmeans(rgb_vector, K, thresh, n_iter, n_attempts)
    center = np.uint8(center)
    result = center[label.flatten()]
    result=result.reshape((img.shape))
    my_clustered_image = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    plt.subplot(1, 2, 2)
    plt.title("My K-Means Clustering (r,g,b) inputs")
    plt.imshow(my_clustered_image)
    plt.axis('off')
    plt.show()
    
    # Second run with rgb_vector as (i,j,r,g,b) where i,j the pixel coordinates
    # and r,g,b the color values
    ijrgb_vector = create_ijrgb_vector(img)
    
    compactness,label,center = kmeans(ijrgb_vector, K, thresh, n_iter, n_attempts)
    center = np.uint8(center)
    result = center[label.flatten()]
    result=result[:,2:].reshape((img.shape)).astype(np.uint8)
    my_clustered_image = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    plt.subplot(1, 2, 1)
    plt.title("My K-Means Clustering (i,j,r,g,b) inputs")
    plt.imshow(my_clustered_image)
    plt.axis('off')
    
    compactness,label,center = cv2.kmeans(ijrgb_vector, K, None, criteria, n_attempts, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    result = center[label.flatten()]
    result=result[:,2:].reshape((img.shape)).astype(np.uint8)
    cv2_clustered_image = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    plt.subplot(1, 2, 2)
    plt.title("OpenCV K-Means Clustering (i,j,r,g,b) inputs")
    plt.imshow(cv2_clustered_image)
    plt.axis('off')
    plt.show()
    
    # img = cv2.imread("data/eiffel_tower.jpg")
    img = cv2.imread("data/eiffel_tower.jpg")
    # Smooth the image using Gaussian filter
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.title("Original Image")
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    img = cv2.GaussianBlur(img, ksize = (3,3), sigmaX=0.8, sigmaY=0.8)
    G = nn_graph(img, k=10)
    current_clusters = segmentation(G, k=550, min_size=300)
    H, W, _ = img.shape
    seg_map = current_clusters.reshape(H, W)

    # Generate a color for each cluster
    unique_clusters = np.unique(current_clusters)
    colors = plt.get_cmap('hsv', len(unique_clusters))
    color_map = {cluster: colors(i)[:3] for i, cluster in enumerate(unique_clusters)} 
    # Create color image
    color_image = np.zeros((H, W, 3), dtype=np.uint8)

    for cluster in tqdm(unique_clusters, desc="Coloring clusters", colour="green"):
        mask = seg_map == cluster
        color = (np.array(color_map[cluster]) * 255).astype(np.uint8)
        color_image[mask] = color
                
    plt.imshow(color_image)
    plt.title("Segmented Image")
    plt.axis('off')
    plt.show()
    

if __name__ == "__main__":
    main()