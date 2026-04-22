import os
import zipfile
import argparse
import cv2
import math
from tqdm import tqdm
import shutil
import mediapipe as mp

def calculate_ear(eye):
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    C = math.dist(eye[0], eye[3])
    if C == 0: return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

def process_file_or_frame(image_path_or_frame, landmarker):
    if isinstance(image_path_or_frame, str):
        frame = cv2.imread(image_path_or_frame)
    else:
        frame = image_path_or_frame
        
    if frame is None:
        return None, None
        
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = landmarker.detect(mp_image)
    
    if results.face_landmarks and len(results.face_landmarks) > 0:
        landmarks = results.face_landmarks[0]
        
        h, w, _ = frame.shape
        left_eye_indices = [33, 160, 158, 133, 153, 144]
        right_eye_indices = [362, 385, 387, 263, 373, 380]
        
        left_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in left_eye_indices]
        right_eye = [(landmarks[i].x * w, landmarks[i].y * h) for i in right_eye_indices]
        
        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)
        
        ear = (left_ear + right_ear) / 2.0
        label = "awake" if ear > 0.25 else "drowsy"
        return label, frame
    return None, None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip_dir", default="./zips", help="Directory with zip files")
    parser.add_argument("--output_dir", default="./dataset", help="Output directory")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.output_dir, "awake"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "drowsy"), exist_ok=True)
    
    if not os.path.exists('face_landmarker.task'):
        print("Downloading face_landmarker.task...")
        import urllib.request
        urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', 'face_landmarker.task')
    
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='face_landmarker.task'),
        running_mode=VisionRunningMode.IMAGE)
        
    if not os.path.exists(args.zip_dir):
        print(f"Zip directory {args.zip_dir} does not exist.")
        return

    frame_count = 0
    temp_dir = "./temp_extract"
    os.makedirs(temp_dir, exist_ok=True)

    with FaceLandmarker.create_from_options(options) as landmarker:
        for zip_name in os.listdir(args.zip_dir):
            if not zip_name.endswith('.zip'):
                continue
            
            zip_path = os.path.join(args.zip_dir, zip_name)
            print(f"Extracting {zip_path}...")
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
                
            for root, _, files in os.walk(temp_dir):
                for file in tqdm(files):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(root, file)
                        label, img = process_file_or_frame(img_path, landmarker)
                        
                        if label:
                            out_path = os.path.join(args.output_dir, label, f"frame_{frame_count}.jpg")
                            cv2.imwrite(out_path, img)
                            frame_count += 1
                    elif file.lower().endswith(('.mp4', '.avi', '.mov')):
                        vid_path = os.path.join(root, file)
                        cap = cv2.VideoCapture(vid_path)
                        while cap.isOpened():
                            ret, frame = cap.read()
                            if not ret:
                                break
                            label, img = process_file_or_frame(frame, landmarker)
                            if label:
                                out_path = os.path.join(args.output_dir, label, f"frame_{frame_count}.jpg")
                                cv2.imwrite(out_path, img)
                                frame_count += 1
                        cap.release()
                        
            # Cleanup temp dir
            for item in os.listdir(temp_dir):
                item_path = os.path.join(temp_dir, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                else:
                    os.remove(item_path)

    shutil.rmtree(temp_dir)
    print(f"Extraction and auto-labeling complete. {frame_count} frames saved.")

if __name__ == "__main__":
    main()
