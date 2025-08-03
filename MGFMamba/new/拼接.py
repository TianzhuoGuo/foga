from osgeo import gdal
import glob
import os

from osgeo import gdal
import glob
import os

def merge_tiffs_average(input_folder, output_file):
    tiff_files = glob.glob(os.path.join(input_folder, '*.tif'))
    if not tiff_files:
        raise RuntimeError("No TIFF files found in the specified folder.")

    # 创建一个虚拟栅格 (VRT) 来自动处理所有的 TIFF 文件的重叠和平均
    vrt_options = gdal.BuildVRTOptions(resampleAlg='average', separate=False)
    temp_vrt = 'temp.vrt'
    vrt = gdal.BuildVRT(temp_vrt, tiff_files, options=vrt_options)
    if vrt is None:
        raise RuntimeError("Failed to create VRT.")

    # 使用 GDAL Translate 转换 VRT 到最终的 TIFF 文件
    gdal.Translate(output_file, vrt, format='GTiff')

    del vrt  # 清理 VRT
    os.remove(temp_vrt)  # 删除临时文件

# 使用示例

input_folder = r'E:\Guotz\BJ_SDTZ\new\predict_label'   # Update this path
output_file = r'E:\Guotz\BJ_SDTZ\new\result\pre_label.tif'  # Update this path
merge_tiffs_average(input_folder, output_file)
