import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

model_yaml_path = r'/home/tdx-pc/CSF2R-Net/ultralytics/cfg/models/yolo11-midfusion-Add.yaml'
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
                project='runs/CSF2R-Net',
                name='CSF2R-Net',
                # resume='', #
                amp=False, #
                # fraction=0.2,
                )

