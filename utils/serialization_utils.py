import io
import json
import pickle


class RenameUnpickler(pickle.Unpickler):
    pass


def renamed_load(file_obj):
    return RenameUnpickler(file_obj).load()


def renamed_loads(pickled_bytes):
    file_obj = io.BytesIO(pickled_bytes)
    return renamed_load(file_obj)


def json_load(path):
    return json.load(open(path))


def json_dump(obj, path, indent=1):
    return json.dump(obj, open(path, 'w'), indent=indent)


def pickle_load(path):
    return pickle.load(open(path, 'rb'))


def pickle_dump(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
