<h1 align="center">Chest Disease Classifier</h1>

<p align="center">
  Deep Learning based Chest X-ray Disease Classification using EfficientNetB0
</p>

<hr>

<h2>Project Overview</h2>

<p>
This project focuses on automatic classification of chest X-ray images to detect
chest diseases using a Convolutional Neural Network (CNN).  
The model is built using the <b>EfficientNetB0</b> architecture and trained with
data augmentation and class weighting techniques to improve performance on
imbalanced datasets.
</p>

---

<h2>Model Architecture</h2>

<ul>
  <li><b>Base Model:</b> EfficientNetB0 (pre-trained)</li>
  <li><b>Fine-tuning:</b> Custom classification head added</li>
  <li><b>Loss Function:</b> Categorical Crossentropy</li>
  <li><b>Optimizer:</b> Adam</li>
</ul>

---

<h2>🛠️ Technologies & Libraries Used</h2>

<ul>
  <li>TensorFlow</li>
  <li>NumPy</li>
  <li>Matplotlib</li>
  <li>Scikit-learn</li>
</ul>

---

<h2>Dataset & Preprocessing</h2>

<ul>
  <li>Chest X-ray image dataset</li>
  <li>Images resized and normalized</li>
  <li>Data augmentation applied:
    <ul>
      <li>Rotation</li>
      <li>Zoom</li>
      <li>Horizontal flipping</li>
      <li>Shifting</li>
    </ul>
  </li>
</ul>

---

<h2>Handling Class Imbalance</h2>

<p>
To address class imbalance in the dataset:
</p>

<ul>
  <li>Class weights were computed using <b>scikit-learn</b></li>
  <li>Weighted loss was applied during training</li>
</ul>

---

<h2>Training Details</h2>

<table>
  <tr>
    <th>Parameter</th>
    <th>Value</th>
  </tr>
  <tr>
    <td>Epochs</td>
    <td>30</td>
  </tr>
  <tr>
    <td>Early Stopping</td>
    <td>Patience = 8</td>
  </tr>
  <tr>
    <td>Batch Size</td>
    <td>Defined during training</td>
  </tr>
</table>

<p>
Early stopping was used to prevent overfitting and restore the best model
weights during training.
</p>

---

<h2>Results & Evaluation</h2>

<ul>
  <li>Training and validation metrics were visualized using Matplotlib</li>
  <li>Model performance evaluated using accuracy and loss curves</li>
</ul>

---

<h2>How to Run the Project</h2>

<ol>
  <li>Clone the repository</li>
  <li>Install required dependencies</li>
  <li>Prepare the dataset</li>
  <li>Run the training or inference script</li>
  <li>Dataset link - https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia</li>
</ol>

```bash
pip install tensorflow numpy matplotlib scikit-learn
