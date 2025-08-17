import numpy as np
import cv2
import matplotlib.pyplot as plt


def convertColorToGrayScale(img, ratio):
    result = img @ ratio
    return np.around(result).astype(np.uint8)


def compute_rms(a, b):
    diff = a - b
    return np.sqrt(np.mean(np.square(diff)))
def evaluate_svd_for_feature_compression_by_metric(matrix):
    U, S, VT = np.linalg.svd(matrix)
    S = np.diag(S)
    k  =len(S)
    approx_list = []
    metric_list = []
    for i in range(1, k+1):
        approx = U[:,:i] @ S[:i,:i] @ VT[:i,:]
        approx_list.append(approx)
        metric_list.append(compute_rms(matrix, approx))
    return metric_list, approx_list, k
 
def draw_metric_information(metric_list, k):
    x_axis = list(range(1,k+1,1))
    plt.xlabel("k")
    plt.ylabel("RMS error")
    plt.plot(x_axis,metric_list, color="r")
    plt.show()
def draw_approx_image(approx_list, k):
    row = 10
    col = 10
    fig = plt.figure(figsize=(25, 25))
    fig_index = 1
    for i in range(0, k, 3):
    # Adds a subplot at the 1st position
        fig.add_subplot(row, col, fig_index)
        # showing image
        plt.imshow(approx_list[i], cmap="gray")
        plt.axis('off')
        plt.title("\nk =" + str(i+1))
        fig_index = fig_index + 1
    plt.show()
        
def main_application():
    color_image = cv2.imread("cat.jpeg")
    color_image = cv2.resize(color_image, (300,300))
    ratio_for_grayscale = [0.2126, 0.7152, 0.0722]
    gray_image = convertColorToGrayScale(color_image, ratio_for_grayscale)
    metric_list, approx_list, k = evaluate_svd_for_feature_compression_by_metric(gray_image)
    print(len(approx_list))
    draw_metric_information(metric_list, k)
    draw_approx_image(approx_list, k)
    
main_application()
 
