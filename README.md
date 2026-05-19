https://colab.research.google.com/drive/1aBhoPk_iZos3IXflbYcFcoF1HXG0eQnK?usp=sharing




import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.cluster import KMeans
X=load_breast_cancer().data
k=KMeans(n_clusters=2)
y=k.fit_predict(X)
plt.scatter(X[:,0],X[:,1],c=y)
plt.scatter(k.cluster_centers_[:,0],k.cluster_centers_[:,1],color='red',marker='x')
plt.title("k-means")
plt.show()
print("Cluster Centers:\n",k.cluster_centers_)
-------------10th



import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import *
faces=fetch_olivetti_faces()
X=faces.data
y=faces.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)
model=GaussianNB()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print("accuracy:",accuracy_score(y_test,y_pred)*100)
print("\n Classification Report")
print(classification_report(y_test,y_pred))
print("\n confusion matrix")
print(confusion_matrix(y_test,y_pred))
plt.figure(figsize=(12,8))
for i in range(15):
  plt.subplot(3,5,i+1)
  plt.imshow(X_test[i].reshape(64,64),cmap='gray')
  plt.title("true:{y_test[i]},pred:{y_pred[i]}")
  plt.axis('off')
plt.show()
--------------9th




import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import accuracy_score
data=load_breast_cancer()
X,y=data.data,data.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
clf= DecisionTreeClassifier()
clf.fit(X_train,y_train)
y_pred=clf.predict(X_test)
print("accuracy:",accuracy_score(y_test,y_pred)*100)
prediction=clf.predict([X_test[0]])
print("predicted class","Benign" if prediction ==1 else "Malignant")
plt.figure(figsize=(12,8))
plot_tree(clf,filled=True)
plt.show()
-----------------------8th



import numpy as np
import matplotlib.pyplot as plt
def lwr(x,X,y,t):
  w=np.diag(np.exp(-np.sum((X-x)**2,axis=1)/(2*t**2)))
  th=np.linalg.inv(X.T@w@X)@X.T@w@y
  return x @ th
np.random.seed(42)
X=np.linspace(0,2*np.pi,100)
y=np.sin(X)+0.1*np.random.randn(100)
Xb=np.c_[np.ones(X.shape),X]
Xt=np.linspace(0,2*np.pi,200)
Xtb=np.c_[np.ones(Xt.shape),Xt]
yp=np.array([lwr(x,Xb,y,0.5)for x in Xtb])
plt.scatter(X,y,color='red')
plt.plot(Xt,yp,color='blue')
plt.title("lwr")
plt.grid(True)
plt.show()
-------------------6th



import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
np.random.seed(42)
X=np.random.rand(100,1)
y=np.array(['class1'if i<0.5 else 'class 2' for i in X.flatten()])
X_train,X_test=X[:50],X[50:]
y_train,y_test=y[:50],y[50:]
k_values=[1,2,3,4,5,20,30]
plt.figure(figsize=(12,8))
for i,k in enumerate(k_values,1):
  knn= KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train,y_train)
  y_pred=knn.predict(X_test)
  print(f"k={k} Accuracy:",knn.score(X_test,y_test))
  plt.subplot(3,3,i)
  plt.scatter(X_test,y_test,label=True)
  plt.scatter(X_test,y_pred,marker='x',label="predicted")
  plt.title("knn")
  plt.xlabel("x-value")
  plt.ylabel("class label")
  plt.grid(True)
  plt.legend()
plt.tight_layout()
plt.show()
---------------------------+5th
