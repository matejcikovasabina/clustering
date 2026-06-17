import tkinter as tk
import numpy as np
import argparse
from PIL import Image, ImageTk
import time

BOUND_MIN = -5000
BOUND_MAX = 5000
CLUSTERS = 20
INITIAL_POINTS = 20
MORE_POINTS = 40000
MAX_ITER = 100

IMG_SIZE = 800
OFFSET_RANGE = 100

def generate_points(initial_count=INITIAL_POINTS, more_points=MORE_POINTS, bound_min=BOUND_MIN,
                    bound_max=BOUND_MAX, offset_range=OFFSET_RANGE, generator=None):
    generator = np.random.default_rng() #random generator
    points = []
    random_points = generator.integers(bound_min, bound_max + 1, size=(initial_count, 2)) #generates random points within bounds, (x,y)
    #converts numpy points to touples
    for point in random_points:
        points.append(tuple(point))
    #genrates additional points
    for _ in range(more_points):
        i = generator.integers(0, len(points)) #randomly picks generated point
        base = np.array(points[i]) #converts to numpy array
        offset = generator.integers(-offset_range, offset_range + 1, size=2) #generates random offset
        new = tuple(np.clip(base + offset, bound_min, bound_max)) #creates tuple with new point, clipped to bounds
        points.append(new)
    return np.array(points)

def assign_clusters(points, centers):
    dists = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2) #computes distances from points to centers
    return np.argmin(dists, axis=1) #assigns each point to nearest center

def compute_centroids(points, labels, k):
    centroids = np.zeros((k, 2))
    for i in range(k):
        cluster = points[labels == i] #selects points assigned to cluster i
        centroids[i] = cluster.mean(axis=0) #computes mean of points in cluster
    return centroids

def compute_medoid(cluster):
    if cluster.shape[0] == 1: #if only one point in cluster, medoid is that point
        return cluster[0]
    distances = np.linalg.norm(cluster[:, None, :] - cluster[None, :, :], axis=2) #computes points distances within cluster
    total_distances = distances.sum(axis=1) #computes total distance for each point to all other points
    return cluster[np.argmin(total_distances)] #returns point with minimum total distance as medoid

def kmeans_centroid(points, k, max_iter=MAX_ITER):
    generator = np.random.default_rng()
    centers = points[generator.choice(len(points), k, replace=False)] #selects unique random points as initial centers
    #repeats until convergence or max iterations
    for _ in range(max_iter):
        labels = assign_clusters(points, centers) #assigns points to nearest center
        new_centers = compute_centroids(points, labels, k) #computes new centers as centroids of clusters
        if np.allclose(new_centers, centers): #checks for convergence
            break
        centers = new_centers
    return labels, centers

def kmeans_medoid(points, k, max_iter=MAX_ITER):
    generator = np.random.default_rng()
    centers = points[generator.choice(len(points), k, replace=False)] #selects unique random points as initial centers
    #repeats until convergence or max iterations
    for _ in range(max_iter):
        labels = assign_clusters(points, centers) #assigns points to nearest center
        new_centers = np.zeros_like(centers)
        for i in range(k):
            cluster = points[labels == i] #selects points assigned to cluster i 
            new_centers[i] = compute_medoid(cluster) #computes new centers as medoids of clusters
        if np.allclose(new_centers, centers): #checks for convergence
            break
        centers = new_centers
    return labels, centers

def divisive_centroid(points, k, max_iter=MAX_ITER):
    clusters = [np.arange(len(points))] 
    #repeats until number of clusters is reached
    while len(clusters) < k:
        worst_idx = None
        worst_mean = -1
        #finds cluster with worst mean distance to centroid
        for i, idx in enumerate(clusters):
            c = points[idx].mean(axis=0) #computes centroid of cluster
            dist = np.mean(np.linalg.norm(points[idx] - c, axis=1)) #computes mean distance to centroid
            if dist > worst_mean and len(idx) > 1: 
                worst_mean, worst_idx = dist, i
        if worst_idx is None: #no cluster can be split further
            break
        idx = clusters.pop(worst_idx) #cluster to split
        subset = points[idx] #points in the cluster
        lbls, cents = kmeans_centroid(subset, 2, max_iter) #splits cluster into 2 using kmeans centroid
        clusters.append(idx[lbls == 0]) 
        clusters.append(idx[lbls == 1])
    labels = np.zeros(len(points), dtype=int) #assigns labels based on clusters
    for i, idx in enumerate(clusters):
        labels[idx] = i 
    centers = np.array([points[idx].mean(axis=0) for idx in clusters]) #computes centroids of final clusters
    return labels, centers

def map_to_image(points, width, height, bound_min=BOUND_MIN, bound_max=BOUND_MAX):
    scale_x = width / (bound_max - bound_min)
    scale_y = height / (bound_max - bound_min)
    x = ((points[:, 0] - bound_min) * scale_x).astype(int)
    y = (height - (points[:, 1] - bound_min) * scale_y).astype(int)
    return np.column_stack((x, y))

def draw_clusters_image(points, labels, centers, width=IMG_SIZE, height=IMG_SIZE):
    mapped = map_to_image(points, width, height)
    img_array = np.ones((height, width, 3), dtype=np.uint8) * 255
    colors = np.array([
        [31, 119, 180],  [255, 127, 14],   [44, 160, 44],    [214, 39, 40],
        [148, 103, 189], [140, 86, 75],    [227, 119, 194],  [127, 127, 127],
        [188, 189, 34],  [23, 190, 207],   [255, 152, 150],  [197, 176, 213],
        [196, 156, 148], [247, 182, 210],  [199, 199, 199],  [219, 219, 141],
        [158, 218, 229], [174, 199, 232],  [255, 187, 120],  [152, 223, 138]
    ], dtype=np.uint8)
    for i, (x, y) in enumerate(mapped):
        if 0 <= x < width and 0 <= y < height:
            img_array[y, x] = colors[labels[i] % len(colors)]
    centers_mapped = map_to_image(centers, width, height)
    for (cx, cy) in centers_mapped:
        img_array[max(0, cy-3):cy+4, max(0, cx-3):cx+4] = [0, 0, 0]
    img = Image.fromarray(img_array, 'RGB')
    return ImageTk.PhotoImage(img)

def mean_distances(points, labels, centers): #computes mean distances of points to their cluster centers
    k = len(centers)
    means = np.zeros(k)
    for i in range(k):
        cluster_points = points[labels == i] #selects points assigned to cluster i
        if len(cluster_points) > 0:
            dists = np.linalg.norm(cluster_points - centers[i], axis=1) #computes distances to center
            means[i] = np.mean(dists)
        else:
            means[i] = 0
    return means

def is_success(means, threshold=500):
    return np.all(means <= threshold) #checks if all mean distances are below threshold

def run_clustering(algo_name, points, n_clusters=CLUSTERS):
    algo = {
        "kmeans_centroid": kmeans_centroid,
        "kmeans_medoid": kmeans_medoid,
        "divisive_centroid": divisive_centroid
    }
    if algo_name not in algo:
        raise ValueError(f"Invalid algorithm name: {algo_name}")
    labels, centers = algo[algo_name](points, n_clusters)
    return labels, centers

def main():
    #parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("algo_name", type=str, help="kmeans_centroid, kmeans_medoid, divisive_centroid")
    args = parser.parse_args()

    points = generate_points()
    labels, centers = run_clustering(args.algo_name, points) 

    means = mean_distances(points, labels, centers) #computes mean distances to cluster centers
    success = is_success(means) #checks if clustering is successful

    print(f"Average distance in clusters: {np.round(means, 1)}")
    print("Success" if success else "Failure")

    root = tk.Tk()
    root.title(f"{args.algo_name}")
    canvas = tk.Canvas(root, width=IMG_SIZE, height=IMG_SIZE, bg="white")
    canvas.pack()
    img = draw_clusters_image(points, labels, centers)
    canvas.create_image(0, 0, anchor="nw", image=img)
    canvas.image = img
    root.mainloop()

if __name__ == "__main__":
    main()
