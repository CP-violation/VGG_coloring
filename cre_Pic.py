import requests
import wenxin_api # 可以通过"pip install wenxin-api"命令安装
import warnings
from PIL import Image
from wenxin_api.tasks.text_to_image import TextToImage
def pic(text):
    wenxin_api.ak = "H64NFXZL7bLAaYSDOgsBGT4niVXCr8Qx"
    wenxin_api.sk = "XjOfjxbuTzTr9078hMs3RSbV8wvSE3tq"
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
rst=pic("荒凉，戈壁，月光，惨淡，沙场")
print (rst['imgUrls'][1])
for i in range(len(rst['imgUrls'])):
    url=rst['imgUrls'][i]
    save_img(url,"data/"+str(i))

for i in range(0,4):
    img = Image.open('data/'+str(i)+'.jpg')
    crop_img = img.crop((0,0,900,900))
    crop_img.save('data/'+str(i)+'.jpg')          #
    warnings.filterwarnings("ignore")

def produceImage(file_in, width, height, file_out):
    image = Image.open(file_in)
    resized_image = image.resize((width, height), Image.ANTIALIAS)
    resized_image.save(file_out)

for i in range(0,4):
    file_in = 'data/'+str(i)+'.jpg'
    width = 256  # 调整的分辨率大小
    height = 256
    file_out = 'data/'+str(i)+'.jpg'
# 分辨率
    produceImage(file_in, width, height, file_out)