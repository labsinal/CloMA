"""
Segmentation tab for the CloMA napari plugin.
"""

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
)

from skimage.segmentation import expand_labels as skimage_expand_labels


from magicgui import magicgui
from napari.layers import Image, Labels

from CloMA.napari_plugin._cloma_tab import CloMATab
from CloMA.segmentation import (
    run_segmentation as run_seg,
    create_circular_mask,
)


class SegmentationTab(CloMATab):
    """
    Segmentation tab of the CloMA plugin.

    This widget combines:
        - a custom threshold selector
        - Gaussian blur controls
        - a magicgui parameter form
        - a live circular mask preview
    """

    def __init__(self, napari_viewer):
        """Create the segmentation tab."""

        super().__init__(napari_viewer)

        self.viewer = napari_viewer

        # Preview layer
        self.preview_layer = None
        self.segmentation_layer = None

        ###############################################################
        # Threshold controls

        threshold_label = QLabel("Threshold")

        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setValue(0)

        self.threshold_spinbox = QSpinBox()
        self.threshold_spinbox.setRange(0, 255)
        self.threshold_spinbox.setValue(0)

        # Synchronize slider and spinbox
        self.threshold_slider.valueChanged.connect(
            self.threshold_spinbox.setValue
        )

        self.threshold_spinbox.valueChanged.connect(
            self.threshold_slider.setValue
        )

        # From contrast button
        self.threshold_button = QPushButton("From contrast")
        self.threshold_button.clicked.connect(
            self.threshold_from_contrast
        )

        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(self.threshold_slider)
        threshold_layout.addWidget(self.threshold_spinbox)
        threshold_layout.addWidget(self.threshold_button)

        ###############################################################
        # Blur controls

        self.blur_checkbox = QCheckBox("Apply Gaussian blur")
        self.blur_checkbox.setChecked(False)

        self.sigma_label = QLabel("Sigma:")

        # Slider: 0-500 -> sigma 0.0-50.0
        self.sigma_slider = QSlider(Qt.Horizontal)
        self.sigma_slider.setRange(0, 500)
        self.sigma_slider.setValue(0)

        # Tick every 5.0 sigma
        self.sigma_slider.setTickInterval(50)
        self.sigma_slider.setTickPosition(QSlider.TicksBelow)

        # Spinbox: sigma 0.0-50.0
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setRange(0.0, 50.0)
        self.sigma_spinbox.setSingleStep(0.1)
        self.sigma_spinbox.setValue(0.0)
        self.sigma_spinbox.setDecimals(1)

        # Synchronize sigma controls
        self.sigma_slider.valueChanged.connect(
            self._update_sigma_from_slider
        )

        self.sigma_spinbox.valueChanged.connect(
            self._update_sigma_from_spinbox
        )

        sigma_layout = QHBoxLayout()
        sigma_layout.addWidget(self.sigma_label)
        sigma_layout.addWidget(self.sigma_slider)
        sigma_layout.addWidget(self.sigma_spinbox)

        # Disable sigma controls when blur is disabled
        self.sigma_checkbox_changed(False)

        self.blur_checkbox.toggled.connect(
            self.sigma_checkbox_changed
        )

        ###############################################################
        # MagicGUI widget

        self.gui = magicgui(
            self.run_segmentation,

            call_button="Run Segmentation",

            image={
                "choices": self.get_image_layers,
            },

            reference={
                "choices": self.get_label_layers,
            },

            circle_mask={
                "widget_type": "FloatSlider",
                "min": 0.50,
                "max": 1.00,
                "step": 0.01,
            },
        )

        self.register_layer_widget(self.gui)

        ###############################################################
        # Label expansion controls

        self.expansion_slider = QSlider(Qt.Horizontal)
        self.expansion_slider.setRange(0, 50)
        self.expansion_slider.setValue(1)

        self.expansion_value = QLabel("1 px")
        self.expansion_slider.valueChanged.connect(
            lambda value: self.expansion_value.setText(f"{value} px")
        )

        expansion_layout = QHBoxLayout()
        expansion_layout.addWidget(QLabel("Expand labels:"))
        expansion_layout.addWidget(self.expansion_slider)
        expansion_layout.addWidget(self.expansion_value)

        self.expand_button = QPushButton("Expand labels")
        self.expand_button.clicked.connect(self.expand_labels)

        self.expansion_selector = magicgui(
            self._set_expansion_layer,
            labels={
                "label": "Label layer",
                "choices": self.get_label_layers,
            },
            call_button=False,
        )
        self.register_layer_widget(self.expansion_selector)

        ###############################################################
        # Live preview connections

        self.gui.image.changed.connect(
            self.update_preview
        )

        self.gui.circle_mask.changed.connect(
            self.update_preview
        )

        ###############################################################
        # Main layout

        layout = QVBoxLayout()

        layout.addWidget(threshold_label)
        layout.addLayout(threshold_layout)

        layout.addWidget(self.blur_checkbox)
        layout.addLayout(sigma_layout)

        layout.addWidget(self.gui.native)

        layout.addLayout(expansion_layout)
        layout.addWidget(self.expansion_selector.native)
        layout.addWidget(self.expand_button)

        layout.addStretch()

        self.setLayout(layout)

    ##################################################################
    # Blur controls

    def sigma_checkbox_changed(self, enabled: bool):
        """
        Enable or disable sigma controls depending on whether
        Gaussian blur is enabled.
        """

        self.sigma_label.setEnabled(enabled)
        self.sigma_slider.setEnabled(enabled)
        self.sigma_spinbox.setEnabled(enabled)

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

    ##################################################################
    # Threshold helper

    def threshold_from_contrast(self):
        """
        Set the threshold equal to the minimum contrast limit
        of the selected image.
        """

        image = self.gui.image.value

        if image is None:
            return

        self.threshold_slider.setValue(
            int(image.contrast_limits[0])
        )

    ##################################################################
    # Preview

    def update_preview(self, *args):
        """
        Update the circular mask preview layer.
        """

        image = self.gui.image.value

        if image is None:
            return

        radius_factor = self.gui.circle_mask.value

        mask = ~create_circular_mask(
            image.data.shape,
            radius=image.data.shape[0] / 2 * radius_factor,
        )

        if self.preview_layer is None:

            self.preview_layer = self.viewer.add_labels(
                mask.astype(int),
                name="Circle mask preview",
                opacity=0.30,
            )

        else:

            self.preview_layer.data = mask.astype(int)

    def show_preview(self):
        """Show preview layer."""

        if self.preview_layer is not None:
            self.preview_layer.visible = True

    def hide_preview(self):
        """Hide preview layer."""

        if self.preview_layer is not None:
            self.preview_layer.visible = False

    ##################################################################
    # Segmentation

    def run_segmentation(
        self,
        image: Image,
        circle_mask: float = 0.97,
        reference: Labels = None,
        remove_border: bool = True,
        preprocess: bool = False,
        invert: bool = True,
    ):
        """
        Run colony segmentation.
        """

        # Read custom threshold
        threshold = self.threshold_slider.value()

        # Read blur controls
        blur = self.blur_checkbox.isChecked()
        sigma = self.sigma_spinbox.value()

        labels = run_seg(
            image=image.data,

            threshold=(
                None
                if threshold == 0
                else threshold
            ),

            circle_mask=circle_mask,

            reference=(
                reference.data
                if reference is not None
                else None
            ),

            remove_border=remove_border,
            preprocess=preprocess,

            blur=blur,
            sigma=sigma,

            invert=invert,
        )

        # Add segmentation result
        self.segmentation_layer = self.viewer.add_labels(
            labels,
            name=f"{image.name}_labels",
        )
    def expand_labels(self):
            """Expand the selected label layer by the selected pixel radius."""

            label_layer = self.expansion_selector["labels"].value

            if label_layer is None:
                return

            distance = self.expansion_slider.value()

            if distance == 0:
                return

            label_layer.data = skimage_expand_labels(
                label_layer.data,
                distance=distance,
            )


    @staticmethod
    def _set_expansion_layer(labels: Labels = None):
        """Store the selected layer for label expansion."""

        return labels