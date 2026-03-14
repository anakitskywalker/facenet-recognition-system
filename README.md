# Face Recognition System using FaceNet

A complete face recognition system built with deep learning that can detect, recognize, and identify faces in images. The system uses MTCNN for face detection and InceptionResnetV1 (FaceNet) for generating face embeddings.

## 🌟 Features

- **Face Detection**: Automatic face detection using MTCNN
- **Face Recognition**: Recognition using pre-trained FaceNet (InceptionResnetV1) model
- **Embedding Database**: Create and store face embeddings for known persons
- **Visual Recognition**: Draw bounding boxes with labels and confidence scores
- **Model Evaluation**: Comprehensive metrics including accuracy, precision, recall, F1-score
- **Threshold Optimization**: Automatic threshold tuning with ROC-like analysis
- **Cross-Platform**: Works in both Google Colab and local Jupyter environments

## 📋 Requirements

- Python 3.7+
- PyTorch
- facenet-pytorch
- OpenCV
- scikit-learn
- matplotlib & seaborn

## 🚀 Installation

1. **Clone or download this repository**

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **For GPU support** (optional but recommended)
   ```bash
   # Install CUDA-enabled PyTorch (visit pytorch.org for your specific version)
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

## 📁 Dataset Structure

**Note**: Datasets are NOT included in this repository due to size and privacy concerns.

### Training Dataset

Create a `dataset/` folder in the project root with this structure:

```
dataset/
├── person1_name/
│   ├── image1.jpg
│   ├── image2.jpg
│   ├── image3.jpg
│   └── ... (3-5 images recommended)
├── person2_name/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── person3_name/
    └── ...
```

**Requirements**:
- **3-5 images per person** (minimum 2, more is better)
- **Clear frontal faces**, well-lit
- **Varied expressions/angles** (slightly different poses)
- **JPEG/PNG format**, any reasonable resolution
- **Folder name = Person's name** (this becomes the label)

### Test Dataset

Create a `test_dataset/` folder with test images:

```
test_dataset/
├── person1_test1.jpg
├── person1_test2.jpg
├── person2_test1.jpg
└── ...
```

### Preparing Your Dataset

1. **Collect images**: Gather 3-5 clear face photos per person
2. **Organize folders**: Create one folder per person in `dataset/`
3. **Compress** (optional): Zip as `dataset.zip` and `test_dataset.zip` for Colab
4. **Place in project**: Put folders in the same directory as the notebook

### Using Your Existing Datasets

I see you already have `dataset.zip` and `test_dataset.zip`! You're all set - just:
- Keep them in the same folder as the notebook
- Run the notebook cells to extract and use them
- These files are automatically excluded from Git (see `.gitignore`)

### Sample Datasets

If you don't have your own dataset, you can use:
- **Labeled Faces in the Wild (LFW)**: Public face dataset
- **VGGFace2**: Large-scale face dataset
- **CelebA**: Celebrity faces dataset
- Or collect your own images from friends/family (with permission!)

## 💻 Usage

### Option 1: Google Colab

1. Upload the notebook to Google Colab
2. Upload your `dataset.zip` and `test_dataset.zip` when prompted
3. Run all cells sequentially

### Option 2: Local Jupyter Notebook

1. Place `dataset.zip` and `test_dataset.zip` in the same directory as the notebook
2. Open the notebook:
   ```bash
   jupyter notebook face_recognition_facenet.ipynb
   ```
3. Run all cells sequentially

### Running the Code

The notebook is organized into sections:

1. **Installation & Imports** - Install dependencies and import libraries
2. **Data Preparation** - Upload and extract datasets
3. **Model Initialization** - Load MTCNN and FaceNet models
4. **Embeddings Database** - Create face embeddings for all persons
5. **Recognition Functions** - Define face recognition functions
6. **Testing** - Test on individual images
7. **Evaluation** - Comprehensive model evaluation with metrics

## 🎯 How It Works

1. **Face Detection**: MTCNN detects faces in images and outputs aligned 160x160 face crops
2. **Embedding Generation**: InceptionResnetV1 converts each face into a 512-dimensional embedding vector
3. **Database Creation**: For each person, multiple face images are averaged into a single representative embedding
4. **Recognition**: New faces are compared against the database using cosine similarity
5. **Threshold Matching**: Faces above the similarity threshold are recognized; others marked as "Unknown"

## 🔧 Model Details

- **Face Detection**: MTCNN (Multi-task Cascaded Convolutional Networks)
  - Detects faces with bounding boxes
  - Performs face alignment
  - Output: 160x160 RGB face images

- **Face Embeddings**: InceptionResnetV1 (FaceNet)
  - Pre-trained on VGGFace2 dataset
  - Generates 512-dimensional embeddings
  - Embeddings are compared using cosine similarity

## 📊 Evaluation Metrics

The notebook includes comprehensive evaluation:

- **Accuracy**: Overall classification accuracy
- **Precision, Recall, F1-Score**: Per-class and weighted metrics
- **Confusion Matrix**: Visual representation of predictions
- **Threshold Optimization**: ROC-like analysis to find optimal similarity threshold
- **Error Analysis**: Detailed breakdown of misclassifications

## 🎨 Visualization

The system provides visual output with:
- **Green boxes**: Correctly recognized faces
- **Orange boxes**: Unknown faces (below threshold)
- **Red boxes**: No face detected
- **Confidence scores**: Similarity scores displayed on labels

## 🔑 Key Functions

### `recognize_face(img_path, threshold=0.6)`
Recognizes a face in an image and returns the person's name with confidence score.

### `recognize_and_draw(img_path, threshold=0.6, show_confidence=True)`
Detects and recognizes faces, drawing bounding boxes with labels on the image.

### `get_similarity_and_prediction(img_path, threshold=0.6)`
Returns prediction and similarity score for evaluation purposes.

## ⚙️ Configuration

You can adjust these parameters:

- **Similarity Threshold** (default: 0.6): Higher = more strict matching
  - Range: 0.0 to 1.0
  - Recommended: 0.5 - 0.7

- **MTCNN Parameters**:
  - `image_size`: Output face size (default: 160)
  - `margin`: Pixels around detected face (default: 20)

## 📈 Performance Tips

1. **Multiple images per person**: Use 3-5 varied images for better accuracy
2. **Image quality**: Use clear, well-lit frontal face images
3. **GPU acceleration**: Run on GPU for faster processing
4. **Threshold tuning**: Use the evaluation section to find optimal threshold

## 🐛 Troubleshooting

**Face not detected**: Ensure faces are clearly visible and well-lit

**Low accuracy**: 
- Add more training images per person
- Adjust similarity threshold
- Ensure varied face angles in dataset

**Out of memory**: 
- Reduce batch size
- Process fewer images at once
- Use CPU instead of GPU for small datasets

## 📝 Notes

- The system automatically detects whether it's running in Google Colab or locally
- Embeddings are saved to `embeddings.pt` for reuse
- Works with both CPU and GPU (automatically detected)
- **Datasets are excluded from Git** - they stay on your local machine only

## 🤝 Credits

- **facenet-pytorch**: [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch)
- **MTCNN**: Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks
- **FaceNet**: A Unified Embedding for Face Recognition and Clustering

## 📄 License

This project is for educational purposes. Please ensure compliance with the licenses of the underlying models and libraries.

## 🔮 Future Improvements

- [ ] Real-time video face recognition
- [ ] Face clustering for unknown faces
- [ ] API endpoint for production deployment
- [ ] Multi-face tracking in videos
- [ ] Fine-tuning on custom datasets

---

**Author**: Ankit Sharma  
**Date**: March 2026
