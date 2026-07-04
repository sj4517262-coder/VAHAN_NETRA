from ultralytics import YOLO

def main():
    print("Downloading yolov8n.pt ...")
    YOLO("yolov8n.pt")
    print("Done. System ready to run with vehicle+CV fallback.")

if __name__ == "__main__":
    main()
