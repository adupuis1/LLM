from .DataHandler import DataHandler

def main():
    data_handler = DataHandler()
    data_type = "reading"
    reading = "the-verdict.txt"
    path = data_handler.download(
        data_type=data_type,
        url="https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt",   
    )
    length = data_handler.readLength(
        data_type=data_type,
        file_name=reading,
    )
    tokens = data_handler.tokenize(
        data_type=data_type,
        file_name=reading
    )

if __name__ == "__main__":
    main()