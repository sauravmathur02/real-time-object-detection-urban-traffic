import os
import logging
from ultralytics import YOLO

class UrbanDetector:
    def __init__(self, model_path='yolov8n.pt'):
        """
        Initializes the YOLO object detection model for urban scenes.
        """
        if model_path == 'yolov8n.pt' and not os.path.exists(model_path):
            fallback = os.path.join('runs', 'detect', 'train_yolov8n', 'weights', 'best.pt')
            if os.path.exists(fallback):
                model_path = fallback
        logging.info(f"Loading weights from {model_path}")
        self.model = YOLO(model_path)
        default_names = [
            "pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"
        ]
        if isinstance(getattr(self.model, "names", None), dict) and len(self.model.names) <= 10:
            self.class_names = self.model.names
            self.urban_classes = list(self.model.names.keys())
        else:
            self.class_names = default_names
            self.urban_classes = list(range(10))

    def detect(self, frame, conf_threshold=0.3):
        """
        Applies YOLO object detection on a provided image frame.
        """
        results = self.model(frame, conf=conf_threshold, classes=self.urban_classes, verbose=False)
        annotated_frame = results[0].plot()
        return results, annotated_frame
