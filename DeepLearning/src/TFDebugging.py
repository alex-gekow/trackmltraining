def setupStrategyWithGPULimits():
    import tensorflow as tf
    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
    tf.get_logger().setLevel(logging.INFO)    
    tf.keras.backend.clear_session()

    physical_devices = tf.config.experimental.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)

    print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
    # tf.debugging.set_log_device_placement(True)
    # tf.profiler.experimental.start(logdir="logs")
    strategy = None
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
      # Restrict TensorFlow to only allocate 1GB of memory on the first GPU
      try:
        # tf.config.set_logical_device_configuration(
        #     gpus[0],
        #     [tf.config.LogicalDeviceConfiguration(memory_limit=1024 * 19)])
        logical_gpus = tf.config.list_logical_devices('GPU')

        # for using multiple GPUs
        strategy = tf.distribute.MirroredStrategy(logical_gpus)

        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
      except RuntimeError as e:
        # Virtual devices must be set before GPUs have been initialized
        print(e)
    else:
        # setup CPU as the strategy
        strategy = tf.distribute.MirroredStrategy()
    return strategy


# call back for GPU memory monitoring
class GpuMemoryCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        import pynvml
        pynvml.nvmlInit()

        deviceCount = pynvml.nvmlDeviceGetCount()
        for i in range(deviceCount):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            print(f"{name} Epoch {epoch+1}: GPU Memory Usage: {mem_info.used / 1024**3:.2f} GB")

        import psutil
        import os, psutil
        p = psutil.Process(os.getpid())
        print("CPU Memory Usage (after  import):", p.memory_info().rss/1024/1024/1024, "GB")


def getLoggerCallBack(name = ""):
    import tensorflow as tf
    logName = 'training_output/logs/' + name + ".log"
    tboard_callback = tf.keras.callbacks.TensorBoard(log_dir = logName,
                                                histogram_freq = 1,
                                                profile_batch = '1,20')

    return tboard_callback

# print function for getting memory
def getMemUsage(message = ""):
    import tensorflow as tf
    import pynvml
    pynvml.nvmlInit()
    deviceCount = pynvml.nvmlDeviceGetCount()
    for i in range(deviceCount):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        print(f"{name} : GPU Memory Usage: {mem_info.used / 1024**3:.2f} GB")

    import psutil
    import os, psutil
    p = psutil.Process(os.getpid())
    print("CPU Memory Usage (after  import):", p.memory_info().rss/1024/1024/1024, "GB")