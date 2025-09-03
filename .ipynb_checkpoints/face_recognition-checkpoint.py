import cv2

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')

# Load image
img = cv2.imread(r"D:\Scan_15-12-2021_1256-scaled-2000x1547.jpg")

if img is None:
    print("⚠️ Error: Could not load image. Check the path or filename.")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect faces with tuned parameters
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,   # smaller step -> detects more faces
    minNeighbors=3,     # lower value -> more sensitive
    minSize=(30, 30)    # minimum size of face to detect
)

print(f"✅ Detected {len(faces)} faces")

# Draw rectangles
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Show result
cv2.imshow('Detected Faces', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
