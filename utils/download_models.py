#!/usr/bin/python
import argparse
import pandas as pd
import subprocess
import shlex
import os

def download_models(url, save_dir):
    cmd = 'wget --quiet --content-disposition --show-progress --progress=bar:force:noscroll --auth-no-challenge --no-check-certificate'+ " "+ url+ " "+'-P'+ save_dir
    args = shlex.split(cmd)
    subprocess.call(args)

def unzip_model_files(model_name,save_dir):
    model_file_path = os.path.join(save_dir,model_name+'.zip')
    cmd = 'unzip -qq'+" " +str(model_file_path)+" "+'-d'+" "+save_dir
    args = shlex.split(cmd)
    subprocess.call(args)
    cmd_rm = 'rm -rf'+" "+model_file_path
    args_rm = shlex.split(cmd_rm)
    subprocess.call(args_rm)

def download_argparser():
    parser = argparse.ArgumentParser(description='Download Models from DropBox')
    parser.add_argument('--save_dir', dest='save_dir', help='downloaded files will be stored here', type=str)
    parser.add_argument('--csv_file_path', dest='csv_file_path', default='./orin-benchmarks.csv', help='csv contains url to download model', type=str)
    downloader_group = parser.add_mutually_exclusive_group()
    downloader_group.add_argument('--all', dest='all', help='all models from DropBox will be downloaded', action='store_true')
    downloader_group.add_argument('--model_name', dest='model_name', help='only specified models will be downloaded', type=str)
    args = parser.parse_args()
    return args

def main():
    downloader_args = download_argparser()
    csv_file = downloader_args.csv_file_path
    save_dir = downloader_args.save_dir
    df = pd.read_csv(csv_file)
    if downloader_args.all:
        for read_index in range(len(df)):
            url = df['URL'].iloc[read_index]
            framework = df['FrameWork'].iloc[read_index]
            model_name = df['ModelName'].iloc[read_index]
            if framework == 'onnx':
                download_models(str(url), save_dir)
                unzip_model_files(model_name=model_name, save_dir=save_dir)
            else:
                download_models(str(url), save_dir)
    elif downloader_args.model_name == 'inception_v4':
        url = df['URL'].iloc[0]
        download_models(url, save_dir)
    elif downloader_args.model_name == 'vgg19':
        url = df['URL'].iloc[1]
        download_models(url, save_dir)
    elif downloader_args.model_name == 'super_resolution':
        url = df['URL'].iloc[2]
        model_name = df['ModelName'].iloc[2]
        download_models(str(url), save_dir)
        unzip_model_files(model_name=model_name, save_dir=save_dir)
    elif downloader_args.model_name == 'unet':
        url = df['URL'].iloc[3]
        download_models(url, save_dir)
    elif downloader_args.model_name == 'pose_estimation':
        url = df['URL'].iloc[4]
        download_models(url, save_dir)
    elif downloader_args.model_name == 'tiny-yolov3':
        url = df['URL'].iloc[5]
        model_name = df['ModelName'].iloc[5]
        download_models(str(url), save_dir)
        unzip_model_files(model_name=model_name, save_dir=save_dir)
    elif downloader_args.model_name == 'resnet':
        url = df['URL'].iloc[6]
        download_models(url, save_dir)
    elif downloader_args.model_name == 'ssd-mobilenet-v1':
        url = df['URL'].iloc[7]
        model_name = df['ModelName'].iloc[7]
        download_models(str(url), save_dir)
        unzip_model_files(model_name=model_name, save_dir=save_dir)

if __name__ == '__main__':
    main()

        

