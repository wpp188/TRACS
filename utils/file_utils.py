import pickle
import os


def _windows_long_path(path):
	path = os.path.abspath(path)
	if os.name != 'nt' or path.startswith('\\\\?\\'):
		return path
	if path.startswith('\\\\'):
		return '\\\\?\\UNC\\' + path[2:]
	return '\\\\?\\' + path

def _ensure_parent_dir(filename):
	parent = os.path.dirname(filename)
	if parent:
		os.makedirs(parent, exist_ok=True)

def _safe_open(filename, mode, *args, **kwargs):
	filename = _windows_long_path(filename)
	_ensure_parent_dir(filename)
	return open(filename, mode, *args, **kwargs)

def _save_csv(df, filename, **kwargs):
	filename = _windows_long_path(filename)
	_ensure_parent_dir(filename)
	df.to_csv(filename, **kwargs)

def _save_pkl(filename, save_object):
	filename = _windows_long_path(filename)
	_ensure_parent_dir(filename)
	writer = open(filename,'wb')
	pickle.dump(save_object, writer)
	writer.close()

def _load_pkl(filename):
	loader = open(_windows_long_path(filename),'rb')
	file = pickle.load(loader)
	loader.close()
	return file
