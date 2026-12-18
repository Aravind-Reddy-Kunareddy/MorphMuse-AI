"""Evaluate the saved sketch CNN and export a confusion-matrix image plus metrics JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT=Path(__file__).resolve().parents[1]
def main():
    import tensorflow as tf
    model=tf.keras.models.load_model(ROOT/"models"/"sketch_cnn.keras")
    data=np.load(ROOT/"datasets"/"processed"/"quickdraw_28x28.npz")
    labels=json.loads((ROOT/"models"/"labels.json").read_text(encoding="utf-8"))
    probs=model.predict(data["x_test"],verbose=0)
    y_pred=probs.argmax(axis=1); y_true=data["y_test"]
    report=classification_report(y_true,y_pred,target_names=labels,output_dict=True,zero_division=0)
    metrics={"test_accuracy":float((y_pred==y_true).mean()),"classification_report":report}
    out=ROOT/"outputs"; out.mkdir(exist_ok=True)
    (out/"evaluation_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    disp=ConfusionMatrixDisplay(confusion_matrix(y_true,y_pred),display_labels=labels)
    fig,ax=plt.subplots(figsize=(9,8)); disp.plot(ax=ax,cmap="Purples",xticks_rotation=35,colorbar=False)
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=160); plt.close(fig)
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Saved metrics and confusion matrix in {out}")

if __name__=="__main__": main()
