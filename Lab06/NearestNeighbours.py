import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
def main():
    # Create points
    points = np.array([[1, 1], [3, 1], [1, 3], [3, 3]])
    print(points.shape)
    # Create a NN-graph with 2 nearest neighbors
    k = 2
    nbrs = NearestNeighbors().fit(points)
    adj_matrix = nbrs.kneighbors_graph(points, n_neighbors=k + 1, mode='distance')
    rows, cols = adj_matrix.nonzero()
    indices = np.where(rows <=cols)
    adj_matrix[rows[indices], cols[indices]] = 0
    print("Adjacency matrix:")
    print(adj_matrix.toarray()) # CSR matrix to numpy.array
    
    print("Rows: ", rows[indices])
    print("Cols: ", cols[indices])
if __name__ == "__main__":
    main()
