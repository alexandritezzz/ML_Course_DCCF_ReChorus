"""复用正式队列，单独运行旧版 DCCF 的初始嵌入正则对照。"""
from run import main


if __name__ == '__main__':
    main(initial=True)
