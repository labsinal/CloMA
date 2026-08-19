"""
Preprocessing tab for the CloMA napari plugin.
"""

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
)

from magicgui import magicgui
from napari.layers import Image

from CloMA.napari_plugin._cloma_tab import CloMATab
from CloMA.extras import preprocess_images


class PreprocessingTab(CloMATab):

    def __init__(self, napari_viewer):
        super().__init__(napari_viewer)

        # Create the magicgui widget
        self.gui = magicgui(
            self.run_preprocessing,

            image={
                "choices": self.get_image_layers,
            },

            call_button="Run preprocessing",

            invert={
                "text": "Invert image",
            },
        )

        self.register_layer_widget(self.gui)

        # ---------------------------------------------------------
        # Blur controls
        # ---------------------------------------------------------

        self.blur_checkbox = QCheckBox("Apply Gaussian blur")
        self.blur_checkbox.setChecked(False)

        self.sigma_label = QLabel("Sigma:")

        # Slider: 0-500 corresponds to sigma 0.0-50.0
        self.sigma_slider = QSlider(Qt.Horizontal)
        self.sigma_slider.setRange(0, 500)
        self.sigma_slider.setValue(0)

        # Tick every 5.0 sigma
        self.sigma_slider.setTickInterval(50)
        self.sigma_slider.setTickPosition(QSlider.TicksBelow)

        # Spinbox: actual sigma value
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setRange(0.0, 50.0)
        self.sigma_spinbox.setSingleStep(0.1)
        self.sigma_spinbox.setValue(0.0)
        self.sigma_spinbox.setDecimals(1)

        # Connect controls
        self.sigma_slider.valueChanged.connect(
            self._update_sigma_from_slider
        )

        self.sigma_spinbox.valueChanged.connect(
            self._update_sigma_from_spinbox
        )

        # Sigma layout
        sigma_layout = QHBoxLayout()
        sigma_layout.addWidget(self.sigma_label)
        sigma_layout.addWidget(self.sigma_slider)
        sigma_layout.addWidget(self.sigma_spinbox)

        # ---------------------------------------------------------
        # Build layout
        # ---------------------------------------------------------

        layout = QVBoxLayout()

        layout.addWidget(self.gui.native)
        layout.addWidget(self.blur_checkbox)
        layout.addLayout(sigma_layout)

        # Add stretch for spacing
        layout.addStretch()

        self.setLayout(layout)

    # -------------------------------------------------------------
    # Sigma synchronization
    # -------------------------------------------------------------

    def _update_sigma_from_slider(self, value: int):
        """
        Convert slider value (0-500) to sigma (0.0-50.0).
        """
        sigma = value / 10.0

        self.sigma_spinbox.blockSignals(True)
        self.sigma_spinbox.setValue(sigma)
        self.sigma_spinbox.blockSignals(False)

    def _update_sigma_from_spinbox(self, value: float):
        """
        Convert sigma (0.0-50.0) to slider value (0-500).
        """
        slider_value = round(value * 10)

        self.sigma_slider.blockSignals(True)
        self.sigma_slider.setValue(slider_value)
        self.sigma_slider.blockSignals(False)

    # -------------------------------------------------------------
    # Preprocessing
    # -------------------------------------------------------------

    def run_preprocessing(
        self,
        image: Image,
        invert: bool = True,
    ):
        """
        Called automatically when the Run button is pressed.
        """

        blur = self.blur_checkbox.isChecked()
        sigma = self.sigma_spinbox.value()

        # Create preprocessed image
        processed = preprocess_images(
            image=image.data,
            invert=invert,
            blur=blur,
            sigma=sigma,
        )

        # Add image as a new layer
        self.viewer.add_image(
            processed,
            name=f"{image.name}_preprocessed",
        )