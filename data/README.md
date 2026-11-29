# Input data

This folder holds the data required to run the EEG-fMRI neurofeedback chain.
It is not part of the repository - put your data here before the first launch
of `launcher/run.py` (see `launcher/config.yaml` for the paths).

## Expected layout

```
data/
├── NF_PSC_cont_155/                 # MRI data of the NF_PSC_cont_155 protocol
│   ├── dicom/                       # *.dcm volumes of the run (Siemens mosaic)
│   ├── rois/                        # ROI files (*.nii / *.mat)
│   ├── protocols/                   # NF_PSC_cont_155_online_eegfmri.ini,
│   │                                # NF_PSC_cont_155_eegfmri.ini and the
│   │                                # stimulation protocol files
│   ├── structural/                  # structural background image (*.nii)
│   └── epi_template/                # EPI motion correction template (*.nii)
└── eeg/
    └── recording.vhdr               # BrainVision EEG recording
                                     # (with recording.eeg and recording.vmrk)
```

The `NF_PSC_cont_155` data (MRI, protocols, templates) and the corresponding
simultaneous EEG-fMRI recording are distributed with the OpenNFT/pyOpenNFT
example packages - see the [pyOpenNFT repository](https://github.com/OpenNFT/pyOpenNFT)
and the [project page](http://opennft.org/).

## Running without an EEG recording

Set `paths.eeg_file` to `null` in `launcher/config.yaml`: NFB then runs its
built-in LSL stream generator (synthetic EEG in µV), and the whole chain,
including the EEG-based prediction server, works without EEG input data.
