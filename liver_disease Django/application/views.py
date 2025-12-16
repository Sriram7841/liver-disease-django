from django.shortcuts import render,HttpResponse


from django.shortcuts import render,redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import login ,logout,authenticate
from django.core.files.storage import default_storage
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login
from django.contrib.auth.decorators import login_required




import tempfile
#create your own views:

def home(request):
    return render(request,'Home.html')

def register(request):
    if request.method == 'POST':
        First_Name = request.POST['name']
        Email = request.POST['email']
        username = request.POST['username']
        password = request.POST['password']
        confirmation_password = request.POST['cnfm_password']
        select_user=request.POST['role']
        if select_user=='admin':
            admin=True
        else:
            admin=False
        if password == confirmation_password:
            if User.objects.filter(username=username).exists():
                messages.error(request, 'Username already exists, please choose a different one.')
                return redirect('register')
            else:
                if User.objects.filter(email=Email).exists():
                    messages.error(request, 'Email already exists, please choose a different one.')
                    return redirect('register')
                else:
                    user = User.objects.create_user(
                        username=username,
                        password=password,
                        email=Email,
                        first_name=First_Name,
                        is_staff=admin
                    )
                    user.save()
                    return redirect('login')
        else:
            messages.error(request, 'Passwords do not match.')
        return render(request, 'register.html')
    return render(request, 'register.html')

def login_view(request):
    if request.method == 'POST':
        username = request.POST['username']
        password = request.POST['password']
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('/')
        else:
            return render(request, 'login.html', {'error': 'Invalid credentials'})
    return render(request, 'login.html')

@login_required
def base(request):
    return render(request, 'base.html')

@login_required
def prediction(request):
    return render(request, 'prediction.html')

def about(request):
    return render(request, 'about.html')


# Load and preprocess the dataset
def logout_view(request):
    logout(request)
    return redirect('home')


import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
import cv2

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Activation, Dropout, Flatten, Conv2D, MaxPooling2D

import pickle
from keras.models import model_from_json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')
global X_train,X_test,y_train,y_test
global targets
global num_classes


path = r"Dataset"
model_folder = "model"
#This will be used as the folder name where the model will be stored.
categories = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
categories
X_file = os.path.join(model_folder, "X.txt.npy") ## Construct file paths for loading and saving NumPy arrays
Y_file = os.path.join(model_folder, "Y.txt.npy")
if os.path.exists(X_file) and os.path.exists(Y_file): ## Check if the files alreadyexist
    X = np.load(X_file)
    Y = np.load(Y_file) ## Load the arrays from the files
    print("X and Y arrays loaded successfully.")
else:
    ## Initialize empty arrays for input and output
    X = [] # input array
    Y = [] # output array
    # Traverse through the directory specified by 'path'
    for root, dirs, directory in os.walk(path):
    # Loop through the files in the directory
        for j in range(len(directory)):
            name = os.path.basename(root)      #extract the category name from the directory path
            print(f'Loading category: {dirs}')     # Print the category being loaded
            print(name+" "+root+"/"+directory[j])    # Print the path of the current image being loaded
            if 'Thumbs.db' not in directory[j]:     ## Check if the current file is not 'Thumbs.db'
                img_array = cv2.imread(root+"/"+directory[j])   ## Read the image fileusing OpenCV
                img_resized = cv2.resize(img_array, (64,64))   # Resize the image to 64x64 pixels
                im2arr = np.array(img_resized)      # Convert the resized image to a NumPy array
                im2arr = im2arr.reshape(64,64,3)    # Reshape the array to match theexpected input shape (64x64x3)
                X.append(im2arr)       # Append the index of the category in categories list to Y
                Y.append(categories.index(name)) # Append the index of the category incategories list to the output array (Y)
    X = np.asarray(X)        ## Convert the lists to NumPy arrays
    Y = np.asarray(Y)
    X = X.astype('float32')      # Convert pixel values to float32 and normalize them to arange between 0 and 1
    X = X / 255               # Normalize pixel values
    Y = to_categorical(Y, num_classes=len(categories))         # Convert labels to one-hot encoding
## Save the processed arrays to files
    np.save(X_file, X)
    np.save(Y_file, Y)
    print("X and Y arrays saved successfully.")
# Shuffle the data using randomly generated indices
indices = np.arange(X.shape[0]) # it give shape of that matrix
np.random.shuffle(indices)
X = X[indices]
Y = Y[indices]


import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error
class SimpleSSO:
    def __init__(self, n_agents, n_iter, bounds, objective_function):
        self.n_agents = n_agents
        self.n_iter = n_iter
        self.bounds = bounds
        self.obj_func = objective_function

    def optimize(self):
        # Randomly initialize agents within bounds
        agents = np.random.randint(self.bounds[0], self.bounds[1] + 1, self.n_agents)
        best_solution = None
        best_score = float('inf')

        for _ in range(self.n_iter):
            for agent in agents:
                fitness = self.obj_func(agent)
                if fitness < best_score:
                    best_score = fitness
                    best_solution = agent

        return best_solution, best_score

# PCA objective function
def pca_objective_function(n_components, data):
    # Ensure n_components is within valid bounds
    n_samples, n_features = data.shape
    n_components = min(n_components, n_samples, n_features)  # Ensure it's within bounds

    if n_components < 1:
        return float('inf')

    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(data)
    reconstructed = pca.inverse_transform(reduced)
    return mean_squared_error(data, reconstructed)
X_flat = X.reshape(X.shape[0], -1)  # Flatten to 2D (622, 12288)

# SSO parameters
n_agents = 10  # Number of agents
n_iter = 3  # Number of iterations
bounds = (1, min(X_flat.shape[0], X_flat.shape[1]))  # Min and max for PCA components

# Initialize and optimize
sso = SimpleSSO(n_agents, n_iter, bounds, lambda n: pca_objective_function(n, X_flat))
optimal_components, optimal_score = sso.optimize()

# Apply PCA with the optimal number of components
#pca = PCA(n_components=optimal_components)
#X_reduced = pca.fit_transform(X_flat)
#num_classes = len(categories)
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=0)

def load_data(request):
    return render(request,'prediction.html',{'upload':categories})

def Dnn_model(request):
    global num_classes

    num_classes = len(categories)

    Model_file = os.path.join(model_folder, "DLmodel.json")        
    Model_weights = os.path.join(model_folder, "DLmodel.weights.h5")  # ✅ Correct here
    Model_history = os.path.join(model_folder, "history.pckl")  
    
    if os.path.exists(Model_file):
        with open(Model_file, "r") as json_file:
            loaded_model_json = json_file.read()
            model = model_from_json(loaded_model_json)
        
        model.load_weights(Model_weights)
        print(model.summary())
        
        with open(Model_history, 'rb') as f:
            accuracy = pickle.load(f)
        
        acc = accuracy['accuracy']
        acc = acc[9] * 100
        print("CNN Model Prediction Accuracy = " + str(acc))
    
    else:
        model = Sequential()
        
        model.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Conv2D(32, (3, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Flatten())
        model.add(Dense(256, activation='relu'))
        model.add(Dense(num_classes, activation='softmax'))
        
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        print(model.summary())
        
        hist = model.fit(X_train, Y_train, batch_size=16, epochs=10, validation_data=(X_test, Y_test), shuffle=True, verbose=2)
        
        model.save_weights(Model_weights)  # ✅ Will now succeed
        
        model_json = model.to_json()
        with open(Model_file, "w") as json_file:
            json_file.write(model_json)
        
        with open(Model_history, 'wb') as f:
            pickle.dump(hist.history, f)
        
        with open(Model_history, 'rb') as f:
            accuracy = pickle.load(f)
        
        acc = accuracy['accuracy'][9] * 100
    
    return render(request, 'prediction.html', {
        'algorithm': 'CNN Model',
        'accuracy': acc,
    })


            
            
import cv2
import numpy as np
import matplotlib.pyplot as plt

def predict_image(model, categories, image_path):
   
    # Load and preprocess the image
    img = cv2.imread(image_path)
    img_resized = cv2.resize(img, (64, 64))  # Resize the image to match the model's input shape
    img_array = np.array(img_resized).reshape(1, 64, 64, 3).astype('float32') / 255  # Normalize and reshape
    
    # Predict the class probabilities
    pred_probability = model.predict(img_array)
    
    # Get the index of the predicted class
    pred_number = np.argmax(pred_probability)
    
    # Get the class name
    output_name = categories[pred_number]
    
    # Display the image with the prediction
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB for proper visualization
    plt.text(10, 10, f'Predicted Output: {output_name}', color='white', fontsize=12, weight='bold', backgroundcolor='black')
    plt.axis('off')
    plt.show()
    
    return output_name
def prediction_view(request):
    Test = True
    global targets
    
    Model_file = os.path.join(model_folder, "DLmodel.json")
    Model_weights = os.path.join(model_folder, "DLmodel.weights.h5")

    predicted_class = None  # Initialize variable
    
    if request.method == 'POST' and request.FILES.get('file'):
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)
        categories = ['Fatty Liver', 'Hepatocellular Carcinoma', 'Liver Cirrhosis']
        
        with open(Model_file, "r") as json_file:
            loaded_model_json = json_file.read()
            model = model_from_json(loaded_model_json)
        
        model.load_weights(Model_weights)
        
        predicted_class = predict_image(model, categories, file_path)
        
        default_storage.delete(file_path)
    
    return render(request, 'prediction.html', {
        'test': Test,
        'predicted_class': predicted_class
    })



            




