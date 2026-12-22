import os
import sys
import glob
import pyspark
from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.linalg import Vectors

jdk_dirs = glob.glob(r"C:\Program Files\Microsoft\jdk-17*")
if jdk_dirs:
    os.environ["JAVA_HOME"] = jdk_dirs[0]
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["SPARK_HOME"] = os.path.dirname(pyspark.__file__)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["PATH"] = (
    os.path.join(os.environ.get("JAVA_HOME", ""), "bin") + ";" +
    r"C:\hadoop\bin;" +
    r"C:\Windows\System32;" +
    os.environ.get("PATH", "")
)

spark = SparkSession.builder \
    .appName("BD22_Setup_Test") \
    .master("local[*]") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("Spark Version:", spark.version)

data = [
    (1.0, Vectors.dense([0.0, 1.1, 0.1])),
    (0.0, Vectors.dense([2.0, 1.0, -1.0])),
    (0.0, Vectors.dense([2.0, 1.3, 1.0])),
    (1.0, Vectors.dense([0.0, 1.2, -0.5]))
]
df = spark.createDataFrame(data, ["label", "features"])
model = LogisticRegression(maxIter=10).fit(df)

print("Model Coefficients:", model.coefficients)
spark.stop()
