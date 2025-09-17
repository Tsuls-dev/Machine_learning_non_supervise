from sklearn.cluster import *
from sklearn.ensemble import *
from sklearn.datasets import make_blobs
from sklearn.datasets import load_digits
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import *

digits = load_digits()
images = digits.images
X =digits.data
y =digits.target
print(X.shape)

# REDUCTION DE DIMENSION
model = PCA(n_components=2)
X_reduce = model.fit_transform(X)

#  Pour trouver la variance qui compris entre 95% et 99% : si nous trouvons la variance entre ce pourcentage => nous changeons le n_components
# cum= np.cumsum(model.explained_variance_ratio_)
# print(cum)
# print(np.argmax(cum > 0.99))

# Pour observer les images compresse(haverina etat initial)
X_recovered = model.inverse_transform(X_reduce)
print(X_recovered.shape)
plt.imshow(X_recovered[0].reshape((8,8)))





# print(X_reduce)
# print(model.components_.shape)
#
# plt.plot(cum)
# plt.colorbar()
plt.show()