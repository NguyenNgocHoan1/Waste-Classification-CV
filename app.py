"""Demo TrashNet. Chạy python app.py trong thư mục chứa checkpoint."""
from pathlib import Path
import os
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
import gradio as gr
import torch
from PIL import ImageOps
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

checkpoint = torch.load(Path(__file__).with_name('mobilenetv2_trashnet.pt'),
                        map_location='cpu', weights_only=True)
names = dict(cardboard='Bìa carton', glass='Thủy tinh', metal='Kim loại',
             paper='Giấy', plastic='Nhựa', trash='Rác khác')
classes = checkpoint['classes']
assert set(classes) == set(names)
net = mobilenet_v2(weights=None, num_classes=len(classes))
net.load_state_dict(checkpoint['state'])
net.eval()
transform = MobileNet_V2_Weights.IMAGENET1K_V2.transforms()

@torch.inference_mode()
def classify(image):
    if image is None:
        raise gr.Error('Hãy chọn ảnh trước khi phân loại.')
    image = ImageOps.exif_transpose(image).convert('RGB')
    p = net(transform(image).unsqueeze(0)).softmax(1)[0].tolist()
    return {names[k]: v for k, v in zip(classes, p)}

with gr.Blocks(title='TrashNet • Phân loại rác') as demo:
    gr.Markdown('# Phân loại rác thải\nChụp một vật ở giữa ảnh, đủ sáng và trên nền đơn giản. Cắt bớt phần nền nếu vật quá nhỏ.')
    with gr.Row():
        photo = gr.Image(type='pil', label='Ảnh một vật', sources=['upload','webcam'], height=320)
        result = gr.Label(num_top_classes=3, label='Ba dự đoán cao nhất')
    with gr.Row():
        clear = gr.ClearButton([photo, result], value='Xóa ảnh')
        submit = gr.Button('Phân loại', variant='primary')
    submit.click(classify, photo, result, api_name='classify')
    gr.Markdown('**Lưu ý** · Điểm softmax thể hiện mức ưu tiên giữa sáu lớp. Mô hình vẫn chọn một lớp khi ảnh không chứa rác. Ảnh có nhiều vật có thể cho kết quả sai.')

if __name__ == '__main__':
    demo.launch(server_name='127.0.0.1', share=False, inbrowser=False)
