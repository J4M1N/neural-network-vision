import numpy as np


def generate_blank():
    return np.zeros((8, 8))
    
def generate_horizontal_line():
    random_index = np.random.randint(0, 8)

    blank_array = generate_blank()

    blank_array[random_index] = 1
    print(blank_array)
    return blank_array

#generate_horizontal_line()



def generate_image_dataset(samples_per_class=100):
    data = []
    labels = []
    for i in range(samples_per_class):
        result = generate_blank()
        data.append(result.flatten())
        labels.append(0)

    for i in range(samples_per_class):
        result = generate_horizontal_line()
        data.append(result.flatten()) 
        labels.append(1)
    
    for i in range(samples_per_class):
        result = generate_vertical_line()
        data.append(result.flatten())
        labels.append(2)

    for i in range(samples_per_class):
        result = generate_diagonal_line()
        data.append(result.flatten())
        labels.append(2)
    X = np.array(data)
    y = np.array(labels)
    return X, y
        
def generate_vertical_line():
    random_index = np.random.randint(0, 8)
    blank_array = generate_blank()
    for line in blank_array:
        line[random_index] = 1
    return blank_array
generate_vertical_line()

def generate_diagonal_line():
    random_index = np.random.randint(0, 8)
    blank_array = generate_blank()
    start_row = 0
    start_col = np.random.randint(0, blank_array.shape[1])
    row, col = start_row, start_col
    while row < blank_array.shape[0] and col < blank_array.shape[1]:
        blank_array[row, col] = 1
        row += 1
        col += 1
    return blank_array
generate_diagonal_line()