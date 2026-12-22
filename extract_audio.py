import os
import subprocess

video_dir = 'C:/Users/Public/Desktop/机器学习论文/ICCV2025-ARL/train_test_data/CREMAD/VideoFlash'
audio_dir = 'C:/Users/Public/Desktop/机器学习论文/ICCV2025-ARL/train_test_data/CREMAD/AudioWAV'

# 创建音频文件夹
os.makedirs(audio_dir, exist_ok=True)

files = [f for f in os.listdir(video_dir) if f.endswith(('.flv', '.mp4'))]
print(f"开始提取 {len(files)} 个视频的音频，请稍候...")

for i, f in enumerate(files):
    in_path = os.path.join(video_dir, f)
    # 把后缀换成 .wav
    out_path = os.path.join(audio_dir, f.split('.')[0] + '.wav')

    if not os.path.exists(out_path):
        # 核心：调用 ffmpeg 剥离音频，并按照模型要求的 22050 采样率保存
        subprocess.run(
            ['ffmpeg', '-loglevel', 'error', '-i', in_path, '-vn', '-acodec', 'pcm_s16le', '-ar', '22050', '-ac', '1',
             out_path, '-y'])

    if (i + 1) % 500 == 0:
        print(f"已完成: {i + 1} / {len(files)}")

print("🎉 全部音频提取完成！")