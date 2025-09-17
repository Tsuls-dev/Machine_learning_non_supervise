from sklearn.cluster import *
from sklearn.ensemble import *
from sklearn.datasets import make_blobs
from sklearn.datasets import load_digits
import numpy as np
import matplotlib.pyplot as plt

digits = load_digits()
images = digits.images
X =digits.data
y =digits.target

print(X.shape)

# MODEL
model = IsolationForest(random_state=0,contamination=0.02)
print(model.fit(X))


outliers = model.predict(X) == -1
print(outliers)
print(images[outliers][0])

plt.imshow(images[outliers][0])
plt.title(y[outliers][0])
plt.show()






# AFFICHER L'IMAGE SUR MATPLOTLIB
# plt.imshow(images[50])
# plt.show()