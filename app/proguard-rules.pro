# 保护 Gson 数据模型
-keep class com.codywon.clearscan.data.** { *; }

# 保护 OpenCV 与 ONNX Runtime JNI 类
-keep class org.opencv.** { *; }
-dontwarn org.opencv.**
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
