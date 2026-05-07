import sys
from PyQt5.QtWidgets import QApplication, QMainWindow
# 导入login_window.py、my_main_window.py里面全部内容
import hy
import h3
import cv2
import numpy as np
import paddle
from UNET import unetGenerator
import requests
import wenxin_api # 可以通过"pip install wenxin-api"命令安装
import os
import warnings
from PIL import Image
from wenxin_api.tasks.text_to_image import TextToImage
import sys
from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import QLabel
from PyQt5 import uic
from PIL import Image
import ctypes
from PyQt5.QtWidgets import QWidget, QApplication, QMessageBox, QLabel, QHBoxLayout, QFrame
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import pyqtSignal, Qt
import untitled
import sys, os, math
from keras.models import load_model
import cv2
import numpy as np
from helper import *
import xiangao
mod = load_model('mod.h5')
ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("myappid")


def pic(text):
    wenxin_api.ak = "acx8vXkbM5BOQIPFyevKsL1WeCRGCEGl"
    wenxin_api.sk = "OX7Y039UtToxHr6U3Yix5qhN7q0maBVl"
    num = 1
    input_dict = {
        "text": text,
        "style": "写实风格",
        "resolution": "256*256",
        "num": num
    }
    rst = TextToImage.create(**input_dict)
    return rst

def save_img(img_url,file_name):
    url = img_url
    res = requests.get(url)
    with open(file_name+'.jpg', 'wb') as f:
        f.write(res.content)
def produceImage(file_in, width, height, file_out):
    image = Image.open(file_in)
    resized_image = image.resize((width, height), Image.ANTIALIAS)
    resized_image.save(file_out)

def get(path):
    from_mat = cv2.imread(path)
    width = float(from_mat.shape[1])
    height = float(from_mat.shape[0])
    new_width = 0
    new_height = 0
    if (width > height):
        from_mat = cv2.resize(from_mat, (512, int(512 / width * height)), interpolation=cv2.INTER_AREA)
        new_width = 512
        new_height = int(512 / width * height)
    else:
        from_mat = cv2.resize(from_mat, (int(512 / height * width), 512), interpolation=cv2.INTER_AREA)
        new_width = int(512 / height * width)
        new_height = 512
    #cv2.imshow('raw', from_mat)
    #cv2.imwrite('raw.jpg',from_mat)
    from_mat = from_mat.transpose((2, 0, 1))
    light_map = np.zeros(from_mat.shape, dtype=np.float)
    for channel in range(3):
        light_map[channel] = get_light_map_single(from_mat[channel])
    light_map = normalize_pic(light_map)
    light_map = resize_img_512_3d(light_map)
    line_mat = mod.predict(light_map, batch_size=1)
    line_mat = line_mat.transpose((3, 1, 2, 0))[0]
    line_mat = line_mat[0:int(new_height), 0:int(new_width), :]
    #show_active_img_and_save('sketchKeras_colored', line_mat, 'sketchKeras_colored.jpg')
    line_mat = np.amax(line_mat, 2)
    #show_active_img_and_save_denoise_filter2('sketchKeras_enhanced', line_mat, 'sketchKeras_enhanced.jpg')
    #show_active_img_and_save_denoise_filter('sketchKeras_pured', line_mat, 'sketchKeras_pured.jpg')
    show_active_img_and_save_denoise('sketchKeras', line_mat, 'sketchKeras'+'.jpg')
    # cv2.imwrite('sketchKeras1.jpg', line_mat)
    cv2.waitKey(0)

class ImageWidget(QWidget):
    group_num = 1  # 图像列表当前组数（页数）
    list_files = []  # 图像文件路径集
    signal_order = pyqtSignal(str)  # 图像项目信号
    signal_page = pyqtSignal(int)  # 页数信号

    def __init__(self, parent=None, dir='./', col=1, w=10, h=None, suit=0):
        super(ImageWidget, self).__init__(parent)
        self.get_files(dir)
        self.col = col
        self.w = w
        self.suit = suit
        if h == None:
            self.h = int(self.w / self.col)
        else:
            self.h = h
        self.setFixedSize(self.w, self.h)
        self.hbox = QHBoxLayout(self)
        self.hbox.setContentsMargins(0, 0, 0, 0)
        self.show_images_list()  # 初次加载形状图像列表

    def get_files(self, dir):  # 储存当前页需加载的图像路径
        for file in os.listdir(path=dir):  # 读取图像路径
            if file.endswith('jpg') or file.endswith('png'):
                self.list_files.append(dir + "/" + file)

    def show_images_list(self):  # 加载图像列表
        for i in range(self.hbox.count()):  # 每次加载先清空内容，避免layout里堆积label
            self.hbox.itemAt(i).widget().deleteLater()
        # 设置分段显示图像，每col个一段
        group_num = self.group_num
        start = 0
        end = self.col
        if group_num > 1:
            start = self.col * (group_num - 1)
            end = self.col * group_num
        count = 0  # 记录当前页载入的label数
        width = int(self.w / self.col)  # 自定义label宽度
        height = self.h  # 自定义label高度
        for index, path in enumerate(self.list_files):  # group_num = 1 则加载前col个，以此类推
            if index < start:
                continue
            elif index == end:
                break
            # 按路径读取成QPixmap格式的图像，根据适应方式调整尺寸
            if self.suit == 0:
                pix = QPixmap(path).scaled(width - 2 * self.col, height - 4)
            elif self.suit == 1:
                pix = QPixmap(path)
                pix = QPixmap(path).scaled(int(pix.width() * height / pix.height()) - 2 * self.col, height - 4)
            elif self.suit == 2:
                pix = QPixmap(path)
                pix = QPixmap(path).scaled(width - 2 * self.col, int(pix.height() * width / pix.width()) - 4)
            label = MyLabel(index)
            label.setPixmap(pix)  # 加载图片
            self.hbox.addWidget(label)  # 在水平布局中添加自定义label
            label.signal_order.connect(self.choose_image)  # 绑定自定义label点击信号
            count += 1
        if not count == self.col:
            for i in range(self.col - count):
                label = QLabel()
                self.hbox.addWidget(label)  # 在水平布局中添加空label补位

    def turn_page(self, num):  # 图像列表翻页
        flag = len(self.list_files)
        if self.group_num == 1 and num == -1:  # 到首页时停止上翻
            QMessageBox.about(self, "Remind", "This is the first page!")
        elif (self.group_num == math.ceil(flag / self.col) and num == 1) or flag == 0:  # 到末页时停止下翻
            QMessageBox.about(self, "Remind", "No more image! ")
        else:
            self.group_num += num  # 翻页
        self.signal_page.emit(self.group_num)
        self.show_images_list()  # 重新加载图像列表

    def choose_image(self, index):  # 选择图像
        self.signal_order.emit(self.list_files[index])


class MyLabel(QLabel):  # 自定义label，用于传递是哪个label被点击了
    signal_order = pyqtSignal(int)

    def __init__(self, order=None):
        super(MyLabel, self).__init__()
        self.order = order
        self.setStyleSheet("border-width: 2px; border-style: solid; border-color: gray")

    def mousePressEvent(self, e):  # 重载鼠标点击事件
        self.signal_order.emit(self.order)


# 创建main_window类继承my_main_window.py里面全部内容
class main_window(hy.Ui_MainWindow, QMainWindow):
    def __init__(self):
        super(main_window, self).__init__()
        self.setupUi(self)
        self.pushButton_2.clicked.connect(self.Text)
        self.pushButton_5.clicked.connect(self.handle)
        self.pushButton.clicked.connect(self.openimage)
        # 设置背景图片
        palette1 = QtGui.QPalette()
        pix = QPixmap('21.png')
        pix = pix.scaled(self.width(), self.height())
        palette1.setBrush(self.backgroundRole(), QtGui.QBrush(pix))
        self.setPalette(palette1)
        self.setAutoFillBackground(True)
        # 设置图标
        self.setWindowIcon(QIcon("hh.ico"))
        # 修改标题
        self.setWindowTitle("基于语义识别的室内设计自动辅助上色系统")

    def Text(self):
        b = self.textEdit.toPlainText()
        rst = pic(b)
        for i in range(len(rst['imgUrls'])):
            url = rst['imgUrls'][i]
            save_img(url, "shape_images/" + str(i))
        for i in range(0, 4):
            img = Image.open('shape_images/' + str(i) + '.jpg')
            crop_img = img.crop((0, 0, 900, 900))
            crop_img.save('shape_images/' + str(i) + '.jpg')  #
            warnings.filterwarnings("ignore")
        for i in range(0, 4):
            file_in = 'shape_images/' + str(i) + '.jpg'
            width = 256  # 调整的分辨率大小
            height = 256
            file_out = 'shape_images/' + str(i) + '.jpg'
            # 分辨率
            produceImage(file_in, width, height, file_out)

    def openimage(self):
        global imgName
        imgName, imgType = QFileDialog.getOpenFileName(self.parentWidget(),
                                                       "打开图片",
                                                       "",
                                                       " *.jpg;;*.png;;*.jpeg;;*.bmp;;All Files (*)")

        png = QtGui.QPixmap(imgName).scaled(self.label_2.width(), self.label_2.height())
        self.label_2.setPixmap(png)

    def handle(self):
        model = unetGenerator.Generator()
        M_path = './UNET/model_params/Mmodel_state3.pdparams'
        layer_state_dictm = paddle.load(M_path)
        model.set_state_dict(layer_state_dictm)

        # path1 ="data/d/data/train/10007.png"
        # path1 = "data/test1.jpg"
        # path1 = "data/test.jpg"
        img = cv2.cvtColor(cv2.imread(path1, flags=cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        # cv2.imwrite(os.path.join("./test", "2955026.png"), cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
        from paddle.vision.transforms import CenterCrop, Resize
        transform = Resize((256, 256))
        img_a = img[:, :512, :]
        img_a = transform(img_a)

        reference_img = paddle.transpose(x=paddle.to_tensor(img_a).unsqueeze(0).astype("float32") / 127.5 - 1,
                                         perm=[0, 3, 1, 2])  # style

        # path2 ="data/t1.jpg"
        path2 = str(imgName)
        print(path2)
        img = cv2.cvtColor(cv2.imread(path2, flags=cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        cv2.imwrite(os.path.join("./test", "t1.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        # from paddle.vision.transforms import CenterCrop,Resize
        # transform = Resize((256,256))
        img_b = img[:, :512, :]
        img_b = transform(img_b)
        sketch_img0 = paddle.transpose(x=paddle.to_tensor(img_b).unsqueeze(0).astype("float32"),
                                       perm=[0, 3, 1, 2])  # content
        sketch_img = paddle.max(sketch_img0 / 255, axis=1, keepdim=True)
        img_fake, _, _, _ = model(sketch_img, reference_img)
        print('img_fake', img_fake.shape)
        # print(img_fake.shape)
        # g_output = paddle.concat([img_fake,g_input1,g_input2],axis = 3).detach()                      # tensor -> numpy
        img_fake = img_fake.transpose([0, 2, 3, 1])[0].numpy()  # NCHW -> NHWC
        print(img_fake.shape)
        img_fake = (img_fake + 1) * 127.5
        reference_img = (reference_img + 1) * 127.5

        sketch_img0 = sketch_img0.transpose([0, 2, 3, 1])[0].numpy()
        reference_img = reference_img.transpose([0, 2, 3, 1])[0].numpy()

        g_output = np.concatenate((sketch_img0, reference_img, img_fake), axis=1)
        g_output = g_output.astype(np.uint8)
        g_output = g_output[:, 512:, :]
        cv2.imwrite(os.path.join("./test", "01.png"), cv2.cvtColor(g_output, cv2.COLOR_RGB2BGR))
        pixmap = QPixmap('test/01.png').scaled(self.label_7.width(),self.label_7.height())
        self.label_7.setPixmap(pixmap)

class login_window(h3.Ui_MainWindow, QMainWindow):
    def __init__(self):
        super(login_window, self).__init__()
        self.setupUi(self)
        # 设置图标
        self.setWindowIcon(QIcon("hh.ico"))
        # 修改标题
        self.setWindowTitle("基于语义识别的室内设计自动辅助上色系统")
        # 设置背景图片
        palette1 = QtGui.QPalette()
        pix = QPixmap('21.png')
        pix = pix.scaled(self.width(),self.height())
        palette1.setBrush(self.backgroundRole(), QtGui.QBrush(pix))
        self.setPalette(palette1)
        self.setAutoFillBackground(True)
class testForm(QWidget, untitled.Ui_Form):
    def __init__(self):
        super(testForm, self).__init__()
        self.setupUi(self)
        # 添加自定义图像组件
        self.image_widget = ImageWidget(self, dir='./shape_images', col=2, w=600)
        self.image_widget.move(20, 100)
        self.pB_previous.clicked.connect(lambda: self.image_widget.turn_page(-1))
        self.pB_next.clicked.connect(lambda: self.image_widget.turn_page(1))  # 图像列表翻页
        self.image_widget.signal_order.connect(self.change_path)
        self.image_widget.signal_page.connect(self.change_page)
        global path
    def change_path(self, path):
        self.lineEdit_path.setText(path)
        global path1
        path1 = path
        print(path)
        pixmap = QPixmap(path).scaled(main_window.label_3.width(),main_window.label_3.height())
        main_window.label_3.setPixmap(pixmap)

    def change_page(self, index):
        self.lineEdit_page.setText(f"第{index}页")
class xiangao1(xiangao.Ui_MainWindow, QMainWindow):
    def __init__(self):
        super(xiangao1, self).__init__()
        self.setupUi(self)
        self.pushButton.clicked.connect(self.openimage)
        # 设置图标
        self.setWindowIcon(QIcon("hh.ico"))
        # 修改标题
        self.setWindowTitle("基于语义识别的室内设计自动辅助上色系统")
        # 设置背景图片
        palette1 = QtGui.QPalette()
        pix = QPixmap('21.png')
        pix = pix.scaled(self.width(),self.height())
        palette1.setBrush(self.backgroundRole(), QtGui.QBrush(pix))
        self.setPalette(palette1)
        self.setAutoFillBackground(True)

    def openimage(self):
        global imgName_1
        imgName_1, imgType = QFileDialog.getOpenFileName(self.parentWidget(),
                                                       "打开图片",
                                                       "",
                                                       " *.jpg;;*.png;;*.jpeg;;*.bmp;;All Files (*)")
        png = QtGui.QPixmap(imgName_1).scaled(self.label.width(), self.label.height())
        self.label.setPixmap(png)
        get(imgName_1)




if __name__ == '__main__':
    app = QApplication(sys.argv)
    # 为main_window类和login_window类创建对象
    main_window = main_window()
    login_window = login_window()
    win = testForm()
    x = xiangao1()
    # 显示登陆窗口
    login_window.show()
    # 将显示main_window与单击登录页面按钮绑定
    login_window.pushButton.clicked.connect(main_window.show)
    main_window.pushButton_3.clicked.connect(win.show)
    main_window.pushButton_4.clicked.connect(x.show)
    # 关闭程序，释放资源
    sys.exit(app.exec_())