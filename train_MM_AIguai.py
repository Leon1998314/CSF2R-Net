import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


model_yaml_path = r'/home/tdx-pc/MGIR-Net/ultralytics/cfg/models/yolo11-midfusion-Add.yaml'
data_yaml_path = './datasets/data_dronevehicle.yaml'
#data_yaml_path = './datasets/data_xxx.yaml'
#data_yaml_path = './datasets/LLVIP.yaml'
if __name__ == '__main__':
    model = YOLO(model_yaml_path)

    model.train(data=data_yaml_path,
                cache=True,
                #cache='disk',
                imgsz=640,
                epochs=500,
                batch=32,
                workers=8,
                device='0',
                project='runs/CMGF-Net',
                name='CMGF-Net',
                # resume='', #
                amp=False, #
                # fraction=0.2,
                )

