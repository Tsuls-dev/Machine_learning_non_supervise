import  numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import *
X,y = make_blobs(n_samples=100,centers=3,cluster_std=1)

# model = KMeans(n_clusters=3)
# print(model.fit(X))
# print(model.labels_)
# print(model.cluster_centers_)
# print(model.inertia_)
# VISUALISATION
# plt.scatter(X[:,0],X[:,1],c=model.predict(X))
# plt.scatter(model.cluster_centers_[:,0],model.cluster_centers_[:,1],c='r')
# plt.show()

inertia = []
K_range  = range(1,10)

for k in K_range:
    model = KMeans(n_clusters=k).fit(X)
    inertia.append(model.inertia_)
plt.plot(K_range,inertia)
plt.xlabel("nombre de clusters")
plt.ylabel("Cout du model(inertia)")
plt.show()