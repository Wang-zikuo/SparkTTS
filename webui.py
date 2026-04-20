
import os
import torch
import soundfile as sf
import logging
import argparse
import gradio as gr
import platform
import socket
import glob
import warnings

from datetime import datetime
from cli.SparkTTS import SparkTTS
from sparktts.utils.token_parser import LEVELS_MAP_UI
from social_links import get_social_links_html
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from modelscope.hub.snapshot_download import snapshot_download

# 设置日志级别
logging.getLogger('modelscope').setLevel(logging.ERROR)
warnings.filterwarnings('ignore')

def get_local_ip():
    """获取本机局域网IP地址"""
    try:
        # 通过连接一个虚拟地址来获取本机IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def scan_audio_files(audio_dir="测试音频"):
    """扫描音频文件夹中的音频文件"""
    audio_files = []
    # 支持的音频格式
    audio_extensions = ['.wav', '.mp3', '.flac', '.ogg']
    
    # 确保文件夹存在
    if not os.path.exists(audio_dir):
        os.makedirs(audio_dir)
        return [("无音频文件", None)]
    
    # 扫描所有支持的音频文件
    for ext in audio_extensions:
        files = glob.glob(os.path.join(audio_dir, f"*{ext}"))
        for file in files:
            name = os.path.basename(file)
            audio_files.append((name, file))
    
    if not audio_files:
        return [("无音频文件", None)]
    
    # 添加一个空选项
    audio_files.insert(0, ("请选择音频文件", None))
    return audio_files


def initialize_model(model_dir="pretrained_models/Spark-TTS-0.5B", device=0):
    """Load the model once at the beginning."""
    logging.info(f"Loading model from: {model_dir}")

    # 根据平台选择合适的设备(CPU/GPU)
    if platform.system() == "Darwin":
        # macOS with MPS support (Apple Silicon)
        device = torch.device(f"mps:{device}")
        logging.info(f"Using MPS device: {device}")
    elif torch.cuda.is_available():
        # System with CUDA support
        device = torch.device(f"cuda:{device}")
        logging.info(f"Using CUDA device: {device}")
    else:
        # Fall back to CPU
        device = torch.device("cpu")
        logging.info("GPU acceleration not available, using CPU")

    model = SparkTTS(model_dir, device)
    return model


def initialize_asr(model_dir="pretrained_models"):
    """初始化达摩ASR模型"""
    try:
        # 设置模型ID和版本
        model_id = 'damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch'
        revision = 'v2.0.5'
        
        # 确保模型目录存在
        os.makedirs(model_dir, exist_ok=True)
        
        # 设置模型下载路径
        model_path = os.path.join(model_dir, "damo_asr")
        
        # 如果模型不存在，下载到指定目录
        if not os.path.exists(model_path):
            print(f"正在下载ASR模型 (版本 {revision})，请稍等...")
            try:
                # 临时禁用 warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model_path = snapshot_download(model_id, 
                                                revision=revision, 
                                                cache_dir=model_dir,
                                                local_files_only=False)
                print(f"ASR模型下载完成，保存在: {model_path}")
            except Exception as e:
                print(f"模型下载失败: {str(e)}")
                print("尝试使用默认缓存路径下载...")
                # 如果指定目录下载失败，使用默认缓存路径
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model_path = snapshot_download(model_id, 
                                                revision=revision)
                print(f"ASR模型下载完成，保存在: {model_path}")
        else:
            print(f"使用已下载的ASR模型: {model_path}")

        # 初始化模型
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inference_pipeline = pipeline(
                task=Tasks.auto_speech_recognition,
                model=model_path,
                model_revision=revision
            )
        return inference_pipeline
    except Exception as e:
        logging.error(f"ASR模型加载失败: {str(e)}")
        return None


def transcribe_audio(audio_path, asr_model):
    """使用达摩ASR转写音频"""
    try:
        if asr_model is None:
            return "ASR模型未正确加载，无法识别"
        
        rec_result = asr_model(audio_path)
        if isinstance(rec_result, dict):
            return rec_result.get('text', '')
        elif isinstance(rec_result, list) and len(rec_result) > 0:
            return rec_result[0].get('text', '')
        else:
            return str(rec_result)
    except Exception as e:
        logging.error(f"音频识别失败: {str(e)}")
        return f"音频识别失败: {str(e)}"


def run_tts(
    text,
    model,
    prompt_text=None,
    prompt_speech=None,
    gender=None,
    pitch=None,
    speed=None,
    save_dir="example/results",
    progress=gr.Progress()
):
    """Perform TTS inference and save the generated audio."""
    logging.info(f"Saving audio to: {save_dir}")

    if prompt_text is not None:
        prompt_text = None if len(prompt_text) <= 1 else prompt_text

    # Ensure the save directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Generate unique filename using timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    save_path = os.path.join(save_dir, f"{timestamp}.wav")

    progress(0, desc="准备开始语音合成...")
    logging.info("Starting inference...")

    # Perform inference and save the output audio
    with torch.no_grad():
        progress(0.3, desc="正在处理文本...")
        wav = model.inference(
            text,
            prompt_speech,
            prompt_text,
            gender,
            pitch,
            speed,
        )
        progress(0.7, desc="正在生成音频...")
        sf.write(save_path, wav, samplerate=16000)

    progress(1.0, desc="语音合成完成！")
    logging.info(f"Audio saved at: {save_path}")

    return save_path


def build_ui(model_dir, device=0):

    # Initialize models
    model = initialize_model(model_dir, device=device)
    asr_model = initialize_asr()

    # 扫描音频文件
    audio_files = scan_audio_files()
    
    def on_audio_select(choice):
        """处理音频文件选择"""
        if choice == "请选择音频文件" or choice == "无音频文件":
            return None, ""
        file_path = next(path for name, path in audio_files if name == choice)
        # 返回文件路径和文件名（不含扩展名）
        filename_without_ext = os.path.splitext(choice)[0]
        return file_path, filename_without_ext

    def on_transcribe(audio_path):
        """处理音频识别请求"""
        if not audio_path:
            return "请先选择或上传音频文件"
        return transcribe_audio(audio_path, asr_model)

    # Define callback function for voice cloning
    def voice_clone(text, prompt_text, prompt_wav_upload, prompt_wav_record, progress=gr.Progress()):
        """
        Gradio callback to clone voice using text and optional prompt speech.
        - text: The input text to be synthesised.
        - prompt_text: Additional textual info for the prompt (optional).
        - prompt_wav_upload/prompt_wav_record: Audio files used as reference.
        """
        prompt_speech = prompt_wav_upload if prompt_wav_upload else prompt_wav_record
        prompt_text_clean = None if len(prompt_text) < 2 else prompt_text

        audio_output_path = run_tts(
            text,
            model,
            prompt_text=prompt_text_clean,
            prompt_speech=prompt_speech,
            progress=progress
        )
        return audio_output_path

    # Define callback function for creating new voices
    def voice_creation(text, gender, pitch, speed, progress=gr.Progress()):
        """
        Gradio callback to create a synthetic voice with adjustable parameters.
        - text: The input text for synthesis.
        - gender: '男声' or '女声'.
        - pitch/speed: Ranges mapped by LEVELS_MAP_UI.
        """
        # Convert Chinese gender labels to English for the model
        gender = "male" if gender == "男声" else "female"
        pitch_val = LEVELS_MAP_UI[int(pitch)]
        speed_val = LEVELS_MAP_UI[int(speed)]
        audio_output_path = run_tts(
            text,
            model,
            gender=gender,
            pitch=pitch_val,
            speed=speed_val,
            progress=progress
        )
        return audio_output_path

    with gr.Blocks() as demo:
        # Use HTML for centered title
        gr.HTML('<h1 style="text-align: center;">王子阔语音合成界面</h1>')
        # Add social media links below the title
        #gr.HTML(get_social_links_html())
        
        with gr.Tabs():
            # Voice Clone Tab
            with gr.TabItem("声音克隆"):
                gr.Markdown(
                    "### 上传参考音频或录音"
                )

                with gr.Row():
                    text_input = gr.Textbox(
                        label="输入文本", 
                        lines=3, 
                        placeholder="请在此输入要合成的文本"
                    )
                    prompt_text_input = gr.Textbox(
                        label="提示音频的文本内容（可选；建议在相同语言克隆时使用）",
                        lines=3,
                        placeholder="请输入提示音频的文本内容",
                    )

                with gr.Row():
                    # 添加音频文件选择下拉框
                    with gr.Column(scale=1):
                        audio_dropdown = gr.Dropdown(
                            choices=[name for name, _ in audio_files],
                            value="请选择音频文件",
                            label="选择测试音频文件",
                        )
                        transcribe_button = gr.Button("手动更新识别音频文本", size="lg")
                    
                    prompt_wav_upload = gr.Audio(
                        sources="upload",
                        type="filepath",
                        label="选择提示音频文件",
                    )
                    prompt_wav_record = gr.Audio(
                        sources="microphone",
                        type="filepath",
                        label="录制提示音频",
                    )
                
                # 添加音频选择和识别的响应
                audio_dropdown.change(
                    on_audio_select,
                    inputs=[audio_dropdown],
                    outputs=[prompt_wav_upload, prompt_text_input],
                )
                
                transcribe_button.click(
                    on_transcribe,
                    inputs=[prompt_wav_upload],
                    outputs=[prompt_text_input],
                )

                audio_output = gr.Audio(
                    label="生成的音频", 
                    autoplay=True, 
                    streaming=True
                )

                generate_buttom_clone = gr.Button("生成音频")

                generate_buttom_clone.click(
                    voice_clone,
                    inputs=[
                        text_input,
                        prompt_text_input,
                        prompt_wav_upload,
                        prompt_wav_record,
                    ],
                    outputs=[audio_output],
                )

            # Voice Creation Tab
            with gr.TabItem("声音创建"):
                gr.Markdown(
                    "### 根据以下参数创建自定义声音"
                )

                with gr.Row():
                    with gr.Column():
                        gender = gr.Radio(
                            choices=["男声", "女声"], 
                            value="男声", 
                            label="性别"
                        )
                        pitch = gr.Slider(
                            minimum=1, 
                            maximum=5, 
                            step=1, 
                            value=3, 
                            label="音调"
                        )
                        speed = gr.Slider(
                            minimum=1, 
                            maximum=5, 
                            step=1, 
                            value=3, 
                            label="语速"
                        )
                    with gr.Column():
                        text_input_creation = gr.Textbox(
                            label="输入文本",
                            lines=3,
                            placeholder="请在此输入要合成的文本",
                            value="您可以通过调整音调和语速等参数来生成自定义声音。",
                        )
                        create_button = gr.Button("创建声音")

                audio_output = gr.Audio(
                    label="生成的音频", 
                    autoplay=True, 
                    streaming=True
                )
                create_button.click(
                    voice_creation,
                    inputs=[text_input_creation, gender, pitch, speed],
                    outputs=[audio_output],
                )

    return demo


def parse_arguments():
    """
    Parse command-line arguments such as model directory and device ID.
    """
    parser = argparse.ArgumentParser(description="Spark TTS Gradio server.")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="pretrained_models/Spark-TTS-0.5B",
        help="Path to the model directory."
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="ID of the GPU device to use (e.g., 0 for cuda:0)."
    )
    parser.add_argument(
        "--server_name",
        type=str,
        default="0.0.0.0",  # 修改默认地址为0.0.0.0以支持局域网访问
        help="Server host/IP for Gradio app."
    )
    parser.add_argument(
        "--server_port",
        type=int,
        default=7860,
        help="Server port for Gradio app."
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public URL. Useful for running on cloud servers."
    )
    parser.add_argument(
        "--no_browser",
        action="store_true",
        help="Don't open the browser automatically."
    )
    return parser.parse_args()

if __name__ == "__main__":
    # Parse command-line arguments
    args = parse_arguments()

    # Get local IP address
    local_ip = get_local_ip()
    
    # Display access URLs
    print("\n" + "="*50)
    print("Spark-TTS 服务已启动，可通过以下地址访问：")
    print(f"请稍等: http://127.0.0.1:{args.server_port}")
    print(f"局域网访问地址: http://{local_ip}:{args.server_port}")
    print("="*50 + "\n")

    # Build the Gradio demo by specifying the model directory and GPU device
    demo = build_ui(
        model_dir=args.model_dir,
        device=args.device
    )

    # Launch Gradio with the specified server name and port
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        inbrowser=not args.no_browser
    )