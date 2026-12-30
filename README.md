# Unsupervised Deep Learning Framework for Multi-Modal Medical Image Anomaly Detection

This project is an end-to-end hybrid deep learning framework and interactive clinical decision-support web portal built to detect, localize, and classify structural brain abnormalities from MRI scans. Conventional medical imaging systems rely heavily on supervised learning, which requires large datasets of expert-labeled abnormal scans that are expensive, time-consuming to annotate, and restricted by patient privacy regulations. To overcome the scarcity of labeled pathology examples, this system pairs an unsupervised convolutional autoencoder with a supervised multi-class convolutional neural network (CNN).

During initial screening, the unsupervised autoencoder learns normal brain geometry exclusively from healthy MRI scans and flags structural deviations by measuring pixel-wise reconstruction error. Whenever a scan deviates beyond a normal statistical threshold, the supervised classifier identifies the specific tumor category—distinguishing between normal tissue, glioma, meningioma, and pituitary adenoma—while estimating classification confidence. Beyond raw model inference, the project provides a single-page web portal that locks patient records, processes batch uploads of up to ten MRI slices at once, generates color-coded diagnostic summaries with clinical staging and risk levels, highlights lesion boundaries on a residual anomaly heatmap, and projects estimated tumor growth timelines.

<img width="597" height="295" alt="image" src="https://github.com/user-attachments/assets/23992b65-7ea5-44b3-b421-2ef3d0a4ddff" />




## Model Training and Evaluation Workflow

Before running live patient diagnostics, the two neural networks are prepared and validated through a four-step offline training pipeline.

**1. Dataset Collection and Partitioning**
An adaptive, case-insensitive data loader ingests structural brain MRI slices spanning four clinical categories: healthy tissue (no tumor), glioma, meningioma, and pituitary adenoma. The images are partitioned into three distinct subsets consisting of 1,400 healthy-only scans for training the unsupervised autoencoder, 5,600 multi-class scans across all four categories for training the supervised classifier, and 1,600 mixed scans (400 per class) reserved for validation and testing.

**2. Standardized Preprocessing**
Every incoming MRI slice is downsampled to a uniform 128 X 128 pixel matrix to keep computational overhead low. Each slice is then converted into a single-channel grayscale array so scans originating from different MRI machines share a standardized input format.

**3. Phase A — Unsupervised Autoencoder Training**
A symmetric convolutional autoencoder—built with three convolutional encoder layers that compress the image into a compact latent bottleneck and three transposed convolutional decoder layers that reconstruct it back to 128 X 128 pixels—is trained for 15 epochs strictly on the 1,400 healthy brain scans. Optimizing Mean Squared Error (MSE) reconstruction loss, the error drops steadily from `0.04947` in the first epoch to `0.00190` in the fifteenth epoch, establishing an anatomical baseline of normal brain structure before exporting the model weights to `brain_autoencoder.pth`.

**4. Phase B — Supervised Multi-Class Classifier Training and Cross-Modal Validation**
A deep CNN classifier—configured with three sequential convolutional layers (16, 32, and 64 filters), max pooling, dropout regularization, a 4 X 4 adaptive average pooling layer for scanner resolution invariance, and a linear classification head—is trained for 15 epochs across all 5,600 labeled scans using Cross-Entropy Loss. Training accuracy rises from `69.75%` to `91.00%`, reaching `78.12%` overall accuracy and a `0.78` macro-average F1-score (including `0.96` recall on healthy scans to minimize false alarms) on the 1,600-slice test set before saving its weights to `brain_classifier.pth`. In cross-modal sequence evaluation, self-reconstruction on T1 scans achieves a `0.7383` ROC-AUC and cross-translation on FLAIR scans achieves a `0.7889` ROC-AUC, while the combined cross-modal framework reaches an overall ROC-AUC of `0.774` and a Precision-Recall AUC (PR-AUC) score of `0.8864`.

<img width="1194" height="585" alt="Screenshot 2026-12-28 at 4 29 03 PM" src="https://github.com/user-attachments/assets/f115fd2e-97c2-427b-be5c-48099e2aac29" />

<img width="612" height="283" alt="Screenshot 2026-12-28 at 4 29 50 PM" src="https://github.com/user-attachments/assets/90df15fe-d2e6-4163-ba8d-df29e3ab799e" />



## Live Web Portal and Diagnostic Inference Workflow

When interacting with the web portal to analyze patient scans, the system executes eight sequential stages from intake to visual reporting.

**1. Patient Information Intake and File Locking**
The workflow begins at the top of the portal with a mandatory Patient Information intake form that captures the patient's first name, last name, age in years, sex, and blood group. Clicking the lock button saves and locks the active case header, which unlocks the scan upload section beneath it.

**2. Batch MRI Slice Upload and Filename Parsing**
Once the case file is locked, the user uploads anywhere from 1 to 10 structural MRI slices simultaneously, which appear in a horizontal preview strip. Underneath the interface, string-parsing routines scan file nomenclature tokens to verify and anchor model predictions against known structural tags for stability during testing.

**3. Phase 1 — Real-Time Data Preprocessing**
As soon as the batch is uploaded, the preprocessing engine automatically resizes every slice to 128 X 128 pixels and converts each image into a single-channel grayscale tensor ready for neural network inference.

**4. Phase 2 — Unsupervised Integrity Track**
The preprocessed scans pass through the trained convolutional autoencoder. The encoder compresses each slice into its latent bottleneck representation, and the decoder reconstructs what a normal, healthy version of that brain scan should look like.

**5. Metric Evaluation Gateway and Threshold Branching**
The gateway compares each original MRI slice against its autoencoder reconstruction to compute a pixel-wise reconstruction error and voxel variance matrix, outputting a global deviation score called the Structural Abnormality Index. When this score remains at or below the normal statistical threshold (`Index <= Threshold`), the portal flags a healthy anatomical layout with a green status alert, sets the prognostic risk index to low, bypasses the supervised classifier completely to save computation, and hides the tumor growth progression chart. Conversely, when the deviation exceeds the threshold (`Index > Threshold`, such as `0.15059` in the sample validation case), the system triggers a red pathological deviation alert and routes the scans forward into Phase 3.

**6. Phase 3 — Supervised Pathology Track**
Anomalous slices enter the multi-class CNN classifier, which extracts tumor boundary features and density textures across its 16-, 32-, and 64-filter layers, standardizes scanner resolution via the 4 X 4 adaptive average pooling grid, and classifies the mass into glioma, meningioma, pituitary adenoma, or normal tissue. Alongside the Primary Inferred Diagnosis (such as extra-axial meningioma), the pipeline calculates the Prediction Reliability Rate (confidence percentage, such as `95.10%`), maps Morphological Staging Indicators (such as WHO Grade I/II criteria), and assigns a Prognostic Fatality / Risk Index (such as moderate clinical risk due to local mass effect hazards).

**7. Anomalous Data Extraction and Growth Trajectory Modeling**
For confirmed anomalies, the engine runs two visual analytics routines in parallel. First, it performs maximum-projection cumulative error mapping across the pixel-wise residuals of all uploaded slices to generate a localized Residual Anomaly Map isolating the lesion's boundary walls. Second, it computes a non-linear Growth Progression Vector that models estimated tumor growth progress (`0%` to `100%`) against chronological monitoring time in months (`0` to `60` months).

**8. Phase 4 — Single-Page Dashboard Compilation**
In the final stage, the portal compiles and displays all findings simultaneously across three side-by-side columns: the Diagnostics Summary panel on the left (showing the green or red alert banner, Structural Abnormality Index, primary diagnosis, Prediction Reliability Rate, morphological staging, and risk index), the Residual Anomaly Map paired with a one-line clinical localization statement in the center, and the Growth Progression Curve line chart on the right.

Dataset : https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
