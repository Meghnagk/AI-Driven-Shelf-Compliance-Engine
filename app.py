import streamlit as st
import cv2
import numpy as np
import sqlite3
import os
import torch
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# ---------------- CONFIG ----------------
DB_PATH = "planogram.db"
MODEL_PATH = "shelf_audit_best_weights.pt"

st.set_page_config(page_title="AI Shelf Compliance Engine", layout="wide")

st.title("🛡️ AI Shelf Compliance Engine")


# ---------------- MODEL LOADING ----------------
@st.cache_resource
def load_model(path):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=path,
        confidence_threshold=0.5,
        device=device
    )


if os.path.exists(MODEL_PATH):
    detection_model = load_model(MODEL_PATH)
else:
    st.error("Model weights not found.")
    st.stop()


# ---------------- DATABASE ----------------
def init_db():

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS item_coordinates
    (shelf_location TEXT, x_center REAL, y_center REAL, width REAL, height REAL)
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS planogram
    (shelf_location TEXT PRIMARY KEY, expected_count INTEGER, ref_image_path TEXT)
    """)

    conn.commit()
    conn.close()


init_db()


# ---------------- UTILITIES ----------------
def calculate_iou(box1, box2):

    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])

    return inter/(area1+area2-inter+1e-6)


def get_color_similarity(img1,img2):

    if img1 is None or img2 is None:
        return 0

    if img1.size==0 or img2.size==0:
        return 0

    hsv1=cv2.cvtColor(img1,cv2.COLOR_BGR2HSV)
    hsv2=cv2.cvtColor(img2,cv2.COLOR_BGR2HSV)

    h1=cv2.calcHist([hsv1],[0,1],None,[50,60],[0,180,0,256])
    h2=cv2.calcHist([hsv2],[0,1],None,[50,60],[0,180,0,256])

    cv2.normalize(h1,h1,0,1,cv2.NORM_MINMAX)
    cv2.normalize(h2,h2,0,1,cv2.NORM_MINMAX)

    return cv2.compareHist(h1,h2,cv2.HISTCMP_CORREL)


def align_images(img,ref):

    g1=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
    g2=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    orb=cv2.ORB_create(5000)

    kp1,des1=orb.detectAndCompute(g1,None)
    kp2,des2=orb.detectAndCompute(g2,None)

    if des1 is None or des2 is None:
        return img,False

    index=dict(algorithm=6,table_number=6,key_size=12,multi_probe_level=1)
    flann=cv2.FlannBasedMatcher(index,dict(checks=50))

    try:
        matches=flann.knnMatch(des1,des2,k=2)
        good=[m for m,n in matches if m.distance<0.7*n.distance]
    except:
        return img,False

    if len(good)<15:
        return img,False

    p1=np.array([kp1[m.queryIdx].pt for m in good],dtype=np.float32)
    p2=np.array([kp2[m.trainIdx].pt for m in good],dtype=np.float32)

    h,_=cv2.findHomography(p2,p1,cv2.RANSAC,5)

    if h is None:
        return img,False

    aligned=cv2.warpPerspective(img,h,(ref.shape[1],ref.shape[0]))

    return aligned,True


def load_uploaded(file):

    bytes=np.frombuffer(file.read(),np.uint8)
    return cv2.imdecode(bytes,1)


# ---------------- TABS ----------------
tab1,tab2=st.tabs(["Setup Master Planogram","Run Audit"])


# =================================================
# TAB 1 — PLANOGRAM SETUP
# =================================================
with tab1:

    st.subheader("Map a New Shelf")

    location=st.text_input("Location ID")

    master_upload=st.file_uploader(
        "Upload Master Shelf Image",
        type=["jpg","jpeg","png"]
    )

    if st.button("Save to Database"):

        if not location or master_upload is None:

            st.warning("Enter location and upload image.")

        else:

            img=Image.open(master_upload)

            path=f"master_{location}.jpg"
            img.save(path)

            result=get_sliced_prediction(
                path,
                detection_model,
                slice_height=640,
                slice_width=640
            )

            conn=sqlite3.connect(DB_PATH)
            cur=conn.cursor()

            cur.execute(
                "DELETE FROM item_coordinates WHERE shelf_location=?",
                (location,)
            )

            for p in result.object_prediction_list:

                x1,y1,x2,y2=p.bbox.to_xyxy()

                w=(x2-x1)/img.size[0]
                h=(y2-y1)/img.size[1]

                cur.execute(
                    "INSERT INTO item_coordinates VALUES (?,?,?,?,?)",
                    (
                        location,
                        (x1/img.size[0])+(w/2),
                        (y1/img.size[1])+(h/2),
                        w,
                        h
                    )
                )

            cur.execute(
                "INSERT OR REPLACE INTO planogram VALUES (?,?,?)",
                (location,len(result.object_prediction_list),path)
            )

            conn.commit()
            conn.close()

            st.success(f"Mapped {len(result.object_prediction_list)} items.")



# =================================================
# TAB 2 — AUDIT
# =================================================
with tab2:

    conn=sqlite3.connect(DB_PATH)

    shelves=[r[0] for r in conn.execute(
        "SELECT shelf_location FROM planogram"
    ).fetchall()]

    conn.close()

    if not shelves:
        st.info("Create a master planogram first.")
        st.stop()

    shelf=st.selectbox("Select Shelf",shelves)

    audit_upload=st.file_uploader(
        "Upload Photo for Audit",
        type=["jpg","jpeg","png"]
    )

    if st.button("Run Audit") and audit_upload:

        conn=sqlite3.connect(DB_PATH)

        ref_path,expected=conn.execute(
            "SELECT ref_image_path,expected_count FROM planogram WHERE shelf_location=?",
            (shelf,)
        ).fetchone()

        master_data=conn.execute(
            "SELECT x_center,y_center,width,height FROM item_coordinates WHERE shelf_location=?",
            (shelf,)
        ).fetchall()

        conn.close()

        ref=cv2.imread(ref_path)

        audit=load_uploaded(audit_upload)

        aligned,_=align_images(audit,ref)

        cv2.imwrite("audit.jpg",aligned)

        result=get_sliced_prediction(
            "audit.jpg",
            detection_model,
            slice_height=640,
            slice_width=640
        )

        matched=set()

        h,w=aligned.shape[:2]

        for i,(xc,yc,ww,hh) in enumerate(master_data):

            mbox=[xc-ww/2,yc-hh/2,xc+ww/2,yc+hh/2]

            mcrop=ref[
                int(mbox[1]*h):int(mbox[3]*h),
                int(mbox[0]*w):int(mbox[2]*w)
            ]

            for pred in result.object_prediction_list:

                abox=[v/w if i%2==0 else v/h for i,v in enumerate(pred.bbox.to_xyxy())]

                if calculate_iou(mbox,abox)>0.45:

                    acrop=aligned[
                        int(abox[1]*h):int(abox[3]*h),
                        int(abox[0]*w):int(abox[2]*w)
                    ]

                    if acrop.size>0:

                        acrop=cv2.resize(acrop,(mcrop.shape[1],mcrop.shape[0]))

                        if get_color_similarity(mcrop,acrop)>0.45:
                            matched.add(i)
                            break


        master_vis=cv2.cvtColor(ref,cv2.COLOR_BGR2RGB)
        audit_vis=cv2.cvtColor(aligned,cv2.COLOR_BGR2RGB)

        for i,(xc,yc,ww,hh) in enumerate(master_data):

            box=[
                int((xc-ww/2)*w),
                int((yc-hh/2)*h),
                int((xc+ww/2)*w),
                int((yc+hh/2)*h)
            ]

            cv2.rectangle(master_vis,(box[0],box[1]),(box[2],box[3]),(0,255,255),3)

            cv2.rectangle(
                audit_vis,
                (box[0],box[1]),
                (box[2],box[3]),
                (0,255,0) if i in matched else (255,0,0),
                3
            )


        col1,col2=st.columns(2)

        with col1:
            st.image(master_vis,caption="Master Planogram")

        with col2:
            st.image(audit_vis,caption="Audit Result (Green=Correct, Red=Missing)")


        st.metric(
            "Compliance",
            f"{int(len(matched)/len(master_data)*100)}%",
            f"{len(matched)}/{len(master_data)} items"
        )
