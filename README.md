# Unsupervised Deep Learning Framework for Multi-Modal Medical Image Anomaly Detection

Hospitals and diagnostic centers generate vast numbers of brain MRI scans every day, yet reviewing them accurately requires significant time and specialized medical expertise. Most conventional medical AI tools rely on supervised learning, meaning they can only learn after being shown thousands of abnormal scans that specialists have manually labeled. In real clinical settings, collecting large sets of labeled tumor scans is slow, costly, and restricted by patient privacy laws, making rare or unusual abnormalities difficult for standard software to detect.

This project removes that dependency by combining an anomaly-detection system with an interactive clinical web portal to screen, locate, and classify brain abnormalities from MRI scans. Instead of needing labeled examples of every possible condition up front, the system first learns what a normal, healthy brain looks like and flags any scan that deviates from that healthy baseline. When an abnormality is detected, the platform identifies the likely condition—distinguishing between healthy tissue, glioma, meningioma, and pituitary tumors—highlights the affected area on a color-coded heat map, builds an interactive 3D view of the mass, tracks how the abnormality changes across scan slices, and prepares a downloadable or emailable medical report for clinical review.

<img width="597" height="295" alt="image" src="https://github.com/user-attachments/assets/23992b65-7ea5-44b3-b421-2ef3d0a4ddff" />

## Project Workflow

The project moves from preparing brain scan patterns to generating a complete patient diagnostic report in the web portal through seven sequential stages.

**1. Organizing and Standardizing MRI Scans**
Brain MRI images are gathered across four categories: healthy brains with no tumor, glioma, meningioma, and pituitary tumors. Because different MRI machines produce images with varying brightness and sizes, every scan is resized into a uniform frame and converted into a standard black-and-white view, alongside a high-contrast version that makes tissue edges easier to inspect.

**2. Learning Healthy Brain Anatomy**
In the initial learning phase, the first AI model studies only healthy brain scans. By practicing how to compress and rebuild normal brain images, it develops a reliable blueprint of healthy anatomy without needing labeled examples of tumors.

**3. Learning to Identify Specific Tumor Types**
In the second learning phase, a companion classification model studies scans from both healthy brains and the three tumor categories. This teaches the system to recognize the distinct shapes, borders, and tissue textures associated with glioma, meningioma, and pituitary tumors once an unusual area is found.


<img width="1194" height="585" alt="Screenshot 2026-12-28 at 4 29 03 PM" src="https://github.com/user-attachments/assets/f115fd2e-97c2-427b-be5c-48099e2aac29" />

<img width="612" height="283" alt="Screenshot 2026-12-28 at 4 29 50 PM" src="https://github.com/user-attachments/assets/90df15fe-d2e6-4163-ba8d-df29e3ab799e" />

**4. Patient Intake and Multi-Slice Upload**
When using the web portal, the workflow begins by entering the patient's details—such as name, patient ID, email address, age, sex, blood group, and consulting doctor—in the sidebar and uploading a sequence of brain MRI slices for evaluation.

**5. Screening Against the Healthy Baseline**
Each uploaded MRI slice is automatically prepared and compared against the system's healthy brain blueprint. If the scan closely matches normal brain structure, the portal assigns a low-risk status. If noticeable structural differences appear, the portal raises a high-risk alert and routes the scans for deeper condition identification.

**6. Tumor Classification, Heat Maps, and 3D Visualization**
For flagged scans, the portal identifies the most likely tumor type and displays clear visual aids across the dashboard. A side-by-side residual heat map highlights the exact location of unusual tissue, an interactive 3D model displays the mass inside the brain boundary, and a progression chart maps how the abnormality shifts across consecutive MRI slices.

**7. Clinical Summary and Report Delivery**
At the end of the workflow, the portal compiles a written diagnostic summary, recommended follow-up actions, patient care precautions, and initial supportive guidance. From the bottom of the screen, the clinician can download the complete report as a formatted PDF, send it directly to the patient's email, or reset the portal for the next case.

Dataset : https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
