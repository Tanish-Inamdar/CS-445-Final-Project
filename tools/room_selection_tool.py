
# Description: This tool modifies the json file associated with the image of a real room.
# this tool selects a room and saves the floor marks/points in the json file.


# Tool that handles simple operations:
# [X]    1: select a room from the saved list (real rooms)
# [X]    2: Open the image selected of a room and select all the required points (A-D) and (E-H) and stick (base, top)
# [X]    3: Save those points to real/calibration/room0?.json file.


import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]          # dataset folder 
ROOMS_DIR = ROOT / "real" / "calibration"
IMAGES_DIR = ROOT / "real" / "rooms"
POINT_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "base", "top"]

# get a list of rooms:
def get_rooms():

    rooms = []
    for path in sorted(ROOMS_DIR.glob("room*.json")):
        rooms.append(path.stem)   # formats: "room01.json" -> "room01"

    return rooms

# open the image of a room
def open_image(room):

    image_path = IMAGES_DIR / f"{room}.jpg"
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not open {image_path}")
    return image

# displays the image on screen
def show_image(image, title="room"):
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)   # lets you resize the window
    cv2.imshow(title, image)
    cv2.waitKey(2000)              # waits milisecs
    cv2.destroyAllWindows()

# select points in image
def select_points(image, labels=POINT_LABELS, title="select points"):

    # instructions: 
    #Select points in order and return {label: [x, y]} in original image pixels. 

    #Scroll up to zoom in at the cursor. Scroll down to zoom out.
    #Left-click to select a point. Right-click to undo. Press Esc to cancel.
    
    points = []
    h, w = image.shape[:2]

    # Fit the initial view on screen 
    display_scale = min(1.0, 1800 / w, 1000 / h)
    view_w = max(1, round(w * display_scale))
    view_h = max(1, round(h * display_scale))

    # The crop is always expressed in original image coordinates.
    x0, y0 = 0, 0
    crop_w, crop_h = w, h
    zoom_level = 0
    max_zoom_level = 8
    zoom_step = 1.5

    def redraw():
        crop = image[y0:y0 + crop_h, x0:x0 + crop_w]

        # select one interpolation- blur or real 
        interpolation = cv2.INTER_AREA if crop_w > view_w else cv2.INTER_LINEAR
        #interpolation = cv2.INTER_AREA if crop_w > view_w else cv2.INTER_NEAREST
        canvas = cv2.resize(crop, (view_w, view_h), interpolation=interpolation)

        for label, (x, y) in zip(labels, points):
            if not (x0 <= x < x0 + crop_w and y0 <= y < y0 + crop_h):
                continue

            # Map the center of the original pixel into the displayed view.
            view_x = int((x - x0 + 0.5) * view_w / crop_w)
            view_y = int((y - y0 + 0.5) * view_h / crop_h)

            cv2.circle(canvas, (view_x, view_y), 4, (0, 0, 255), 1)
            cv2.putText(
                canvas, label, (view_x + 7, view_y - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA
            )

        cv2.imshow(title, canvas)

        if len(points) < len(labels):
            cv2.setWindowTitle(
                title,
                f"Click {labels[len(points)]} | Zoom: {zoom_step ** zoom_level:.1f}x"
                " | Scroll: zoom | Right-click: undo | Esc: cancel")
        else:
            cv2.setWindowTitle(
                title, "Done! Press any key to accept | Right-click: undo | Esc: cancel")

    def on_mouse(event, x, y, flags, param):
        nonlocal x0, y0, crop_w, crop_h, zoom_level

        if not (0 <= x < view_w and 0 <= y < view_h):
            return

        # Cursor position as a fraction of the displayed view.
        u = (x + 0.5) / view_w
        v = (y + 0.5) / view_h

        if event == cv2.EVENT_MOUSEWHEEL:
            delta = (flags >> 16) & 0xFFFF
            if delta >= 0x8000:
                delta -= 0x10000
            if delta == 0:
                return

            direction = 1 if delta > 0 else -1
            new_level = max(0, min(zoom_level + direction, max_zoom_level))
            if new_level == zoom_level:
                return

            zoom_level = new_level
            zoom = zoom_step ** zoom_level
            new_w = max(1, round(w / zoom))
            new_h = max(1, round(h / zoom))

            # Keep the same image location under the cursor as the zoom changes.
            x0 = max(0, min(round(x0 + u * (crop_w - new_w)), w - new_w))
            y0 = max(0, min(round(y0 + v * (crop_h - new_h)), h - new_h))
            crop_w, crop_h = new_w, new_h
            redraw()

        # left mouse click
        elif event == cv2.EVENT_LBUTTONDOWN and len(points) < len(labels):
            # Convert the click back to the original photo's pixel coordinates.
            image_x = x0 + int(u * crop_w)
            image_y = y0 + int(v * crop_h)
            points.append((image_x, image_y))
            redraw()

        # right mouse click
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
            redraw()

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, view_w, view_h)
    cv2.setMouseCallback(title, on_mouse)
    redraw()

    result = None
    while True:
        key = cv2.waitKey(20) & 0xFF

        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 27:  # Esc
            break
        if len(points) == len(labels) and key != 255:
            result = {label: [x, y] for label, (x, y) in zip(labels, points)}
            break

    cv2.destroyAllWindows()
    return result

# save the selected points into json file:
def save_points(room, points, image):

    # Write the clicked pixels into real/calibration/roomXX.json. 
    # Every other field stays the same
    json_path = ROOMS_DIR / f"{room}.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    # check for saved data (rewrite)
    saved = data["calibration"]["image_points"] + data["test"]["image_points"]
    if any(p[0] is not None for p in saved):
        answer = input(f"{json_path.name} already has points. Overwrite them? [y/N] ")
        if answer.strip().lower() != "y":
            print("Not saved")
            return False

    # Image dimensions:
    height, width = image.shape[:2]
    data["image_width"] = width
    data["image_height"] = height

    # A-D
    new_points = []
    for label in data["calibration"]["labels"]:
        new_points.append(points[label])
    data["calibration"]["image_points"] = new_points

    # E-H
    new_points = []
    for label in data["test"]["labels"]:
        new_points.append(points[label])
    data["test"]["image_points"] = new_points

    # stick: "base" -> base_pixel, "top" (top of the stick) -> top_pixel
    data["height_reference"]["base_pixel"] = points["base"]
    data["height_reference"]["top_pixel"] = points["top"]

    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(points)} points to {json_path.name}")
    return True


# main 

def main(room):

    #this is main:
    print("this is main")

    # selected room:
    print(f"selected room: {room}")

    # opens room image:
    image = open_image(room)
    # show image:
    show_image(image, room)

    # select points:
    points = select_points(image)
    if points is None:
        print("Cancelled, nothing saved")
        return
    for label, (x, y) in points.items():
        print(f"{label:>6}: ({x}, {y})")

    # save to json file:
    save_points(room, points, image)
    


if __name__ == "__main__":

    # default data:
    rooms = get_rooms()
    print(f"Select a room from this list: {rooms}")
    room_input = input("open room: ")


    main(room_input)
