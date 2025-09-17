from sklearn.cluster import *
from sklearn.ensemble import *
from sklearn.datasets import make_blobs
import numpy as np
import matplotlib.pyplot as plt

X,y = make_blobs(n_samples=50,cluster_std=0.05,centers=1)
X[-1,:] = np.array([2.25,5])

# ISOLATION FOREST
model = IsolationForest(contamination=0.02)
print(model.fit(X))
print(model.fit(X))
plt.scatter(X[:,0],X[:,1],c = model.predict(X))
plt.show()

