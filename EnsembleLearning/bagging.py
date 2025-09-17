import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import  make_moons
from sklearn.linear_model import *
from sklearn.model_selection import *
from sklearn.neighbors import *
from sklearn.tree import  *
# DATASET
X,y = make_moons(n_samples=500,noise=0.3,random_state=0)

# plt.scatter(X[:,0],X[:,1],c=y)
# plt.colorbar()
# plt.show()

# TRAIN/TEST/VAl
X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=0,test_size=0.3)

# VOTING CLASSIFIER
from sklearn.ensemble import *

model1 = SGDClassifier(random_state=0)
model2 = DecisionTreeClassifier(random_state=0)
model3 = KNeighborsClassifier(n_neighbors=2)
model4 = VotingClassifier([('SGD',model1),
                           ('Tree',model2),
                           ('KNN',model3)],voting='hard')
for model in (model1,model2,model3,model4):
    model.fit(X_train,y_train)
    print(model.__class__.__name__, model.score(X_test,y_test))

MODEL = BaggingClassifier(n_estimators=100,estimator=KNeighborsClassifier())
print(MODEL.fit(X_train,y_train))
print(MODEL.score(X_test,y_test))

MODEL2= RandomForestClassifier(n_estimators=100)
print(MODEL2.fit(X_train,y_train))
print(MODEL2.score(X_test,y_test))

