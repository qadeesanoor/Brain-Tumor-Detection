# Brain Tumor Detection

An AI-based brain tumor detection system that uses **Deep Learning and Convolutional Neural Networks (CNNs)** to classify MRI brain images.

The project covers the complete image classification pipeline, including image preprocessing, localization, cropping, normalization, augmentation, CNN model training, evaluation, and single-image prediction.

## Overview

Brain tumor detection from MRI images is an important application of computer vision and medical image analysis.

This project uses a CNN to learn visual patterns from brain MRI images and classify them according to whether a tumor is detected.

The project demonstrates how deep learning can be applied to medical image classification using Python and TensorFlow/Keras.

## Project Workflow

```text
MRI Brain Images
       |
       v
Data Loading
       |
       v
Image Preprocessing
       |
       v
Localization & Cropping
       |
       v
Normalization
       |
       v
Data Augmentation
       |
       v
CNN Model
       |
       v
Model Training
       |
       v
Model Evaluation
       |
       v
Tumor Prediction
```

## Key Features

* MRI brain image classification
* Image preprocessing
* Image normalization
* Tumor localization
* Image cropping
* Data augmentation
* CNN-based classification
* Model training and validation
* Confusion matrix evaluation
* Model prediction visualization
* Single-image prediction
* Flask-based prediction application
* HTML-based frontend

## Dataset

The project works with MRI brain images used for brain tumor classification.

The images go through several preprocessing stages before being used for model training.

### Raw Images

The original MRI images are loaded and inspected to understand the dataset and image characteristics.

### Localization

Image localization is performed to identify the relevant region of the MRI image.

### Cropping

The localized region is cropped to focus the model on the relevant part of the image.

### Normalization

Image pixel values are normalized before being passed to the neural network.

Normalization helps provide consistent input values and can improve model training.

### Data Augmentation

On-the-fly augmentation is applied to generate variations of training images.

This helps the model generalize better to images that may have different orientations or visual characteristics.

## Data Preprocessing Pipeline

```text
Raw MRI Image
      |
      v
Localization
      |
      v
Cropping
      |
      v
Normalization
      |
      v
Augmentation
      |
      v
CNN Input
```

## Model

The project uses a **Convolutional Neural Network (CNN)** implemented with TensorFlow/Keras.

CNNs are particularly suitable for image classification because they can automatically learn spatial patterns and visual features from images.

The network learns features progressively through convolutional operations and uses these learned features to classify MRI images.

## Model Training

The model is trained using the preprocessed and augmented MRI images.

The training process includes:

* Training data
* Validation data
* Image normalization
* Data augmentation
* CNN optimization
* Performance monitoring

The training results are analyzed to observe the model's learning behavior.

## Model Evaluation

The trained model is evaluated using test data.

The project includes several evaluation and visualization components.

### Confusion Matrix

A confusion matrix is used to analyze classification performance.

It shows:

* Correct predictions
* Incorrect predictions
* Classification errors

This provides a clearer understanding of how well the model distinguishes between the target classes.

### Model Predictions

The project also visualizes model predictions to compare the predicted class with the actual class.

### Single Image Prediction

A single MRI image can be provided to the trained model for prediction.

The prediction pipeline is:

```text
Input MRI Image
       |
       v
Preprocessing
       |
       v
Normalization
       |
       v
CNN Model
       |
       v
Prediction
       |
       v
Predicted Class
```

## Technologies and Libraries

The project uses:

* **Python** — Main programming language
* **TensorFlow / Keras** — Deep learning and CNN implementation
* **OpenCV** — Image processing and preprocessing
* **NumPy** — Numerical operations
* **Matplotlib** — Data and image visualization
* **Scikit-learn** — Model evaluation
* **Jupyter Notebook** — Model development and experimentation
* **Flask** — Web-based prediction application
* **HTML** — Frontend interface

These technologies are also listed in the repository's project description.

## Project Structure

```text
Brain-Tumor-Detection/
│
├── Augmented Images.png
├── Confusion Matrix.png
├── Cropped Images.png
├── Localization.png
├── Model Predictions.png
├── Normalized Data Sample.png
├── On Fly Augmentation.png
├── Raw Data Samples.png
├── Single Image prediction.png
│
├── app.py
├── index.html
├── brain tumor detection.ipynb
│
├── Report OF notebook.pdf
├── Report of notebook.pdf
│
├── LICENSE
└── README.md
```

The repository currently contains the notebook, Flask application, HTML interface, preprocessing/model-result visualizations, and project reports.

## Jupyter Notebook

The main development and experimentation are contained in:

```text
brain tumor detection.ipynb
```

The notebook covers the major stages of the project, including:

1. Loading the dataset
2. Exploring MRI images
3. Image preprocessing
4. Localization
5. Cropping
6. Normalization
7. Data augmentation
8. CNN model development
9. Model training
10. Model evaluation
11. Prediction

## Web Application

The repository also contains:

```text
app.py
index.html
```

The Flask backend provides the prediction functionality, while `index.html` provides the frontend interface.

This allows the trained model to be used through a web-based interface instead of only making predictions inside the notebook.

## Running the Notebook

Install the required libraries:

```bash
pip install tensorflow keras opencv-python numpy matplotlib scikit-learn flask
```

Clone the repository:

```bash
git clone https://github.com/qadeesanoor/Brain-Tumor-Detection.git
```

Move into the project directory:

```bash
cd Brain-Tumor-Detection
```

Open the notebook:

```text
brain tumor detection.ipynb
```

Run the notebook cells sequentially to reproduce the preprocessing, training, evaluation, and prediction workflow.

## Running the Web Application

The project includes a Flask application in:

```text
app.py
```

Run:

```bash
python app.py
```

After starting the Flask server, open the address displayed by Flask in your browser and use the provided interface to make predictions.

## Results and Visualizations

The repository includes visual outputs from different stages of the project, including:

* Raw MRI image samples
* Cropped images
* Localization results
* Normalized image samples
* Augmented images
* On-the-fly augmentation
* Model predictions
* Confusion matrix
* Single-image prediction

These visualizations help demonstrate both the preprocessing pipeline and the model's performance.

## Requirements

A basic `requirements.txt` for the project can contain:

```text
tensorflow
keras
opencv-python
numpy
matplotlib
scikit-learn
flask
```

Install them using:

```bash
pip install -r requirements.txt
```

## Limitations

This project is intended for **educational and research purposes**.

The model should not be used as a substitute for professional medical diagnosis. Real-world medical diagnosis requires qualified medical professionals and clinically validated systems.

Model performance may also be affected by:

* Dataset size
* Image quality
* Class distribution
* MRI acquisition differences
* Image preprocessing
* Variations between training and real-world images

## Future Improvements

Possible improvements include:

* Using transfer learning with ResNet, EfficientNet, or MobileNet
* Increasing dataset size and diversity
* Hyperparameter tuning
* Cross-validation
* Adding precision, recall, and F1-score
* Adding ROC-AUC evaluation
* Improving tumor localization
* Using advanced segmentation techniques
* Adding confidence scores
* Improving the web interface
* Deploying the application online
* Adding explainable AI techniques such as Grad-CAM

## Conclusion

The Brain Tumor Detection project demonstrates the application of **Deep Learning and Computer Vision** to MRI image classification.

By combining preprocessing, localization, cropping, normalization, augmentation, and CNN-based classification, the project provides a complete workflow for developing and evaluating an image-based tumor detection system.

The addition of a Flask backend and HTML frontend also provides a foundation for using the trained model through a web application.

## License

This project is available under the **Apache-2.0 License**.

