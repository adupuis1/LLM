import urllib.request
import re
from pathlib import Path

class DataHandler :
    def __init__(self, base_dir="data"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    def download(self, data_type, url):
        target_dir = self.base_dir / data_type
        target_dir.mkdir(parents=True, exist_ok=True)

        file_name = url.split("/")[-1]
        file_path = target_dir / file_name

        if file_path.exists():
            print("Already downloaded:", file_path)
            return file_path
        
        urllib.request.urlretrieve(url, file_path)
        print("Saved to:", file_path)
        return file_path

    def readLength(self, data_type, file_name):
        file_path = self.base_dir / data_type / file_name
        if file_path.exists() == False:
            print("file does not exit:", file_path)
            return 0
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        print("total number of characters:", len(raw_text))
        return len(raw_text)

    def tokenize(self, data_type, file_name):
        file_path = self.base_dir / data_type /file_name
        if file_path.exists() == False:
            print("file does not exist:". file_path)
            return []
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        result = re.split(r' (\s)', raw_text)
        print(result)
        return result


