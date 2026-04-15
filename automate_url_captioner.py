import requests 
from bs4 import BeautifulSoup as bs
from PIL import Image
from io import BytesIO
from transformers import AutoProcessor, BlipForConditionalGeneration
import gradio as gr
import glob
import os

processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")



def progm(url, path):
    ls = {}

    if url :
        
        try :
            header = {"User-Agent": "Mozilla/5.0"}
            response = requests.get(url, headers=header)

            with open("captions.txt", "w") as captions_file:
                
                soup = bs(response.text, 'html.parser')
                list_img = soup.find_all("img")
                
                for idx ,img_tag in enumerate(list_img) :
                    try :
                        url_img = img_tag.get('data-src') or img_tag.get('src')
                        if img_tag.get('srcset') :
                            url_img = img_tag['srcset'].split()[0]
                        if not url_img :
                            continue

                        if url_img.endswith(".svg"):
                            continue
                        
                        
                        if url_img.startswith("//"):
                            url_img = "https:"+url_img
                        elif url_img.startswith("/"):
                            url_img = url + url_img
                        
                        elif url_img.startswith("http://"):
                            url_img = url_img.replace("http://","https://")
                        elif url_img.startswith("https://"):
                            url_img = url_img
                        else :
                            url_img = url +'/'+ url_img

                        r = requests.get(url_img, headers = header)
                        raw_img = r.content

                        rgb_img = Image.open(BytesIO(raw_img)).convert("RGB")

                        inp = processor(images = rgb_img, return_tensors = "pt")
                        rslt = model.generate(**inp, max_length=50)
                        caption = processor.decode(rslt[0], skip_special_tokens=True)

                        captions_file.write(f"{url_img} : {caption}\n\n\n")

                        ls[f'\n photo N {idx} with url :'+url_img] = caption+'\n'
                    except Exception as e :
                        print(f"issue is {e} in image numbre {idx}")
                return ls
        except Exception as e :
                        print(f"issue is {e} ")
    
    else :
        try : 
            image_exts = ["jpg", "jpeg", "png"]  # specify the image file extensions to search for
            # Open a file to write the captions
            with open("captions.txt", "w") as caption_file:
            # Iterate over each image file in the directory
                for idx , image_ext in enumerate(image_exts):
                    for img_path in glob.glob(os.path.join(path, f"*.{image_ext}")):
                        # Load your image
                        rgb_img = Image.open(img_path).convert('RGB')
                        inp = processor(images = rgb_img, return_tensors = "pt")
                        rslt = model.generate(**inp, max_length=50)
                        caption = processor.decode(rslt[0], skip_special_tokens=True)

                        caption_file.write(f"{img_path} : {caption}\n\n\n")

                        ls[f'\n photo N {idx} with url :'+img_path] = caption+'\n'
                return ls
        except Exception as e :
            print(f"issue is {e} ")
  
    


iface = gr.Interface(fn = progm ,
                    inputs=[gr.Textbox(label="Enter URL"), gr.Textbox(label="Enter Path (Optional)")],
                    outputs ="text" )

iface.launch( debug = True)
