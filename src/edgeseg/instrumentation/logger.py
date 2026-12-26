import logging

def setup_logger(path):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(path)], force=True)
    return logging.getLogger('edgeseg')
