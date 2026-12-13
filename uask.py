import cv2
import numpy as np
import time

# 2. Madde: Arka plandaki 3-5 piksellik parazitleri elemek için minimum alan eşiği
MIN_AREA = 500


# 7. Madde: Kodun en az 1 fonksiyon kullanılarak düzenlenmesi
def process_frame(frame):
    # Görüntüyü BGR'den HSV renk uzayına çevir
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 1. Madde (mask_blue): Mavi renk aralığı ve maskesi
    lower_blue = np.array([100, 120, 70])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # 1. Madde (mask_red): Kırmızı 0-10 ve 170-179 Hue aralıklarında iki maskenin birleşimi
    # (Ten rengi ve oda ışığını kırmızı sanmaması için S=160, V=100 alt sınırı kullanıldı)
    lower_red1 = np.array([0, 160, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 160, 100])
    upper_red2 = np.array([179, 255, 255])

    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    # 1. Madde (contour_blue): Mavi nesnelerin kontur ve merkezlerinin çizileceği görüntü
    contour_blue = frame.copy()

    # 3, 4 ve 5. Maddeler: Birden fazla mavi nesneyi ayrı ayrı bul, kontur ve merkez noktası çiz
    contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blue_detected = False

    for cnt in contours_blue:
        if cv2.contourArea(cnt) > MIN_AREA:
            blue_detected = True
            # Mavi nesnenin etrafına yeşil kontur çiz
            cv2.drawContours(contour_blue, [cnt], -1, (0, 255, 0), 2)

            # Ağırlık merkezini hesapla ve belirgin nokta koy (hareket ettikçe takip eder)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(contour_blue, (cx, cy), 6, (0, 0, 255), -1)

    # Kırmızı nesne tespiti (minimum alan eşiği ile)
    contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    red_detected = any(cv2.contourArea(cnt) > MIN_AREA for cnt in contours_red)

    return mask_blue, mask_red, contour_blue, blue_detected, red_detected


def main():
    # 1. Madde: Bilgisayar kamerasını aç
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera açılamadı!")
        return

    # 3 pencereyi ekrana rahat sığacak şekilde boyutlandır ve yerleştir
    cv2.namedWindow("contour_blue", cv2.WINDOW_NORMAL)
    cv2.namedWindow("mask_blue", cv2.WINDOW_NORMAL)
    cv2.namedWindow("mask_red", cv2.WINDOW_NORMAL)

    cv2.resizeWindow("contour_blue", 420, 300)
    cv2.resizeWindow("mask_blue", 420, 300)
    cv2.resizeWindow("mask_red", 420, 300)

    cv2.moveWindow("contour_blue", 0, 0)      # Sol üst
    cv2.moveWindow("mask_blue", 440, 0)       # Sağ üst
    cv2.moveWindow("mask_red", 0, 340)        # Sol alt

    last_print_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        mask_blue, mask_red, contour_blue, blue_detected, red_detected = process_frame(frame)

        # 6. Madde: Öncelik kırmızıda olacak şekilde terminale mesaj yazdır
        # (IDLE'ın donmaması için mesajlar yarım saniyede bir yazdırılır)
        now = time.time()
        if now - last_print_time > 0.5:
            if red_detected:
                print("Tehdit Algılandı")
                last_print_time = now
            elif not blue_detected:
                print("Nesne Bulunamadı")
                last_print_time = now

        # 1. Madde: Üç ayrı pencereyi göster
        cv2.imshow("mask_blue", mask_blue)
        cv2.imshow("mask_red", mask_red)
        cv2.imshow("contour_blue", contour_blue)

        # 8. Madde: Q tuşuna basıldığında programı sonlandır
        if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
